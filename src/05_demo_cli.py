"""
第 4 步：终端版 Demo —— 命令行运行「Otsu vs U-Net 集成+TTA」分割

定位
----
- 推理链：双模型集成 + TTA5。本脚本是当前唯一的演示入口（网页版暂不做，
  等功能定型后再考虑）。
- 单张模式：给一张图，输出三联图（原图/掩膜/叠加）+ 耗时；能找到 GT 时顺带算 IoU/Dice。
- 批量模式：给一个目录，逐张处理并输出汇总表。

用法
----
    # 单张（自动找同名 _segmentation GT，找到就算 IoU/Dice）
    python src/05_demo_cli.py data/processed/val/images/ISIC_0012345.jpg

    # 批量：整个 val 集（约 519 张，集成+TTA 下大约 25 秒）
    python src/05_demo_cli.py data/processed/val/images --out outputs/cli_demo_val

    # 快速模式：只跑单模型、不开 TTA（约快 10 倍）
    python src/05_demo_cli.py <路径> --single-model --no-tta

输出
----
- 结果图与掩膜 PNG 写入 --out 目录（默认 outputs/cli_demo）
- 终端打印逐张指标 + 批量汇总；有 GT 时汇总 IoU/Dice 均值
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from configs.config import CHECKPOINT_DIR, IMG_SIZE, OUTPUT_DIR  # noqa: E402
from src.pipeline_utils import (  # noqa: E402
    MASK_SUFFIX, read_image, read_mask, resize_pair, save_mask, save_rgb,
    to_3ch, overlay_mask,
)
from src.quality_gate import format_line, gate  # noqa: E402
from src.lesion_analysis import analyze as lesion_analyze, draw_card  # noqa: E402
from src import lesion_visuals as lv  # noqa: E402
from src.lesion_classifier import classify, format_line as classify_line  # noqa: E402

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODELS: list = []          # [(model, weight), ...]


# ============================================================
# 模型加载（双模型集成，成员权重等权）
# ============================================================
def _load_member(ckpt_path: Path, weight: float) -> None:
    import segmentation_models_pytorch as smp

    ck = torch.load(ckpt_path, map_location=DEVICE, weights_only=False)
    model = smp.Unet(
        encoder_name=ck.get("encoder", "resnet34"),
        encoder_weights=None,
        in_channels=3,
        classes=1,
    ).to(DEVICE)
    model.load_state_dict(ck["model"])
    model.eval()
    MODELS.append((model, weight))
    print(f"  集成成员：{ckpt_path.name}  (epoch={ck.get('epoch')}, "
          f"val_iou={ck.get('val_iou')})")


def load_model(use_bnd: bool = True) -> None:
    ck_best = CHECKPOINT_DIR / "unet_best.pth"
    if not ck_best.exists():
        raise FileNotFoundError(f"找不到 {ck_best}，请先运行 python src/03_train_unet.py")
    print(f"加载模型（device={DEVICE.type}）")
    _load_member(ck_best, 1.0 if not use_bnd else 0.5)
    if use_bnd:
        ck_bnd = CHECKPOINT_DIR / "unet_bnd.pth"
        if ck_bnd.exists():
            _load_member(ck_bnd, 0.5)
        else:
            print("  未找到 unet_bnd.pth，退化为单模型（无集成）")
    # CUDA 预热：避免首张推理耗时虚高（kernel 编译 / 显存分配）
    if DEVICE.type == "cuda":
        dummy = torch.rand(1, 3, IMG_SIZE, IMG_SIZE, device=DEVICE)
        with torch.no_grad():
            prob_ensemble(dummy)


# ============================================================
# 推理（双模型集成 + TTA5）
# ============================================================
def _tta_modes():
    ident = lambda t: t  # noqa: E731
    return [
        (ident, ident),
        (lambda t: torch.flip(t, [3]), lambda p: torch.flip(p, [2])),
        (lambda t: torch.flip(t, [2]), lambda p: torch.flip(p, [1])),
        (lambda t: torch.rot90(t, 1, [2, 3]), lambda p: torch.rot90(p, -1, [1, 2])),
        (lambda t: torch.rot90(t, -1, [2, 3]), lambda p: torch.rot90(p, 1, [1, 2])),
    ]


def prob_ensemble(x: torch.Tensor, use_tta: bool = True) -> torch.Tensor:
    """(1,3,H,W) -> 平均概率 (1,H,W)。权重和为 1 的成员加权 + TTA 折数平均。"""
    total = torch.zeros(x.shape[0], x.shape[2], x.shape[3], device=x.device)
    w_sum = sum(w for _, w in MODELS)
    modes = _tta_modes() if use_tta else _tta_modes()[:1]
    with torch.no_grad():
        for model, w in MODELS:
            for fwd, inv in modes:
                total += (w / w_sum) * inv(torch.sigmoid(model(fwd(x)))[:, 0])
    return total / len(modes)   # 关键：对 TTA 折数取平均，否则概率范围膨胀到 [0, 折数]


def predict(img_rgb: np.ndarray, use_tta: bool = True) -> tuple[np.ndarray, float]:
    """RGB uint8 -> (mask01, 耗时ms)。"""
    img_r, _ = resize_pair(img_rgb, np.zeros(img_rgb.shape[:2], np.uint8), IMG_SIZE)
    x = torch.from_numpy(img_r.transpose(2, 0, 1).astype(np.float32) / 255.0)[None].to(DEVICE)
    if DEVICE.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    prob = prob_ensemble(x, use_tta)[0].cpu().numpy()
    if DEVICE.type == "cuda":
        torch.cuda.synchronize()
    return (prob > 0.5).astype(np.uint8), (time.perf_counter() - t0) * 1000


def otsu_predict(img_rgb: np.ndarray) -> tuple[np.ndarray, float]:
    from src.otsu_lib import otsu_segment

    img_r, _ = resize_pair(img_rgb, np.zeros(img_rgb.shape[:2], np.uint8), IMG_SIZE)
    t0 = time.perf_counter()
    return otsu_segment(img_r), (time.perf_counter() - t0) * 1000


# ============================================================
# 指标 / GT 查找
# ============================================================
def iou_dice(pred: np.ndarray, gt: np.ndarray) -> tuple[float, float]:
    inter = int(np.logical_and(pred > 0, gt > 0).sum())
    union = int(np.logical_or(pred > 0, gt > 0).sum())
    iou = inter / union if union else 1.0
    s_p, s_g = int((pred > 0).sum()), int((gt > 0).sum())
    dice = 2 * inter / (s_p + s_g) if (s_p + s_g) else 1.0
    return iou, dice


def find_gt(img_path: Path) -> Path | None:
    """GT 约定：processed 目录 masks/{stem}.png；原始目录 {stem}_segmentation.png。"""
    stem = img_path.stem
    cands = [img_path.parent / "masks" / f"{stem}.png",
             img_path.parent.parent / "masks" / f"{stem}.png",
             img_path.parent / "masks" / f"{stem}{MASK_SUFFIX}.png",
             img_path.parent / f"{stem}{MASK_SUFFIX}.png"]
    for c in cands:
        if c.exists():
            return c
    return None


def process_one(img_path: Path, out_dir: Path, use_tta: bool, save: bool,
                use_gate: bool = True) -> dict:
    img = read_image(img_path)
    pred_ms, otsu_ms = 0.0, 0.0

    pred, pred_ms = predict(img, use_tta)
    otsu, otsu_ms = otsu_predict(img)

    img_r, _ = resize_pair(img, np.zeros(img.shape[:2], np.uint8), IMG_SIZE)

    gt_path = find_gt(img_path)
    iou = dice = None
    gt = None
    if gt_path is not None:
        _, gt = resize_pair(img, read_mask(gt_path), IMG_SIZE)
        iou, dice = iou_dice(pred, gt)

    # 质量门控：只用图像 + 预测掩膜，不需要 GT
    g = gate(img_r, pred) if use_gate else None

    # 病灶形态学分析（ABCD）：同样只用图像 + 预测掩膜
    ana = lesion_analyze(img_r, pred) if use_gate else None

    if save:
        panels = [img_r, to_3ch(otsu), to_3ch(pred), overlay_mask(img_r, pred)]
        gt_path_out = None
        if gt_path is not None:
            panels.append(overlay_mask(img_r, gt, color=(60, 200, 90)))
            gt_path_out = gt_path.name
        tri = np.hstack(panels)
        save_rgb(out_dir / f"{img_path.stem}_compare.jpg", tri)
        save_mask(out_dir / f"{img_path.stem}_pred.png", pred)
        if ana is not None:
            card_dir = out_dir / "lesion_cards"
            card_dir.mkdir(parents=True, exist_ok=True)
            draw_card(img_r, pred, ana, str(card_dir / f"{img_path.stem}_abcd.png"))
            save_rgb(out_dir / f"{img_path.stem}_seg.png", lv.seg_image(img_r, pred))
            lv.draw_analysis_fig(img_r, pred, ana, str(out_dir / f"{img_path.stem}_analysis.png"))

    gt_s = f"IoU={iou:.4f} Dice={dice:.4f} (GT: {gt_path.name})" if iou is not None else "无GT"
    # 通俗易懂版输出（完整数字仍在 cli_demo_results.json 里）
    if ana is not None:
        gd = ana["grades"]
        parts = []
        if gd.get("asym") == "低":
            parts.append("形状基本对称")
        elif gd.get("asym") == "高":
            parts.append("形状明显不对称")
        if gd.get("bgrad") == "低":
            parts.append("边界清晰规整")
        elif gd.get("bgrad") == "高":
            parts.append("形状明显拉长")
        if gd.get("c_hetero") == "低":
            parts.append("颜色均匀")
        elif gd.get("c_hetero") == "高":
            parts.append("颜色混杂")
        if gd.get("diam_rel") == "高":
            parts.append("病灶偏大")
        elif gd.get("diam_rel") == "低":
            parts.append("病灶很小")
        if gd.get("tex") == "低":
            parts.append("纹理细腻")
        elif gd.get("tex") == "高":
            parts.append("纹理粗乱")
        if gd.get("bz") == "高":
            parts.append("过渡带杂乱")
        gt_plain = (f"分割结果与医生标注重合 {iou * 100:.0f}%" if iou is not None
                    else "无医生标注，只做分割")
        print(f"  {img_path.name}｜{gt_plain}（分割耗时 {pred_ms / 1000:.2f} 秒）")
        print(f"      [分析] {'、'.join(parts) or '各形态量都在正常范围'}")
    else:
        print(f"  {img_path.name}｜分割耗时 {pred_ms / 1000:.2f} 秒")
    if g is not None:
        gate_word = {"可信": "分割可信", "注意": "分割基本可信", "警告": "分割不可信，建议人工复核"}.get(
            g["level"], g["level"])
        print(f"      门控：{gate_word}（{g['reason']}）")
    cls_line = None
    if ana is not None:
        cls = classify(img_r, pred, ana["values"])
        if cls is not None:
            maybe = ("恶性可能性偏高" if cls["label"] == "恶性" else "恶性可能性不高")
            print(f"      [分类] {maybe}，倾向{cls['label']}｜主要看：{cls['reason']}｜仅供参考，非诊断")
            fl = cls.get("formula_line") or ""
            m = re.search(r"数据权重\s*[0-9.]+→(恶性|良性)", fl)
            if m:
                fv = m.group(1)
                note = "" if fv == cls["label"] else "——它只看形状大小，本系统多看颜色纹理，以 [分类] 为准"
                print(f"      [公式] 四特征打分表判「{fv}」{note}")
            cls_line = classify_line(cls)
    if save and ana is not None:
        print(f"      图：{img_path.stem}_seg.png（分割）/ {img_path.stem}_analysis.png（指标分析图）"
              f"｜ lesion_cards/{img_path.stem}_abcd.png（ABCD 卡片）")

    return dict(name=img_path.name, iou=iou, dice=dice,
                unet_ms=pred_ms, otsu_ms=otsu_ms,
                gate_level=(g["level"] if g else None),
                gate_est_iou=(g["est_iou"][2] if g and g["est_iou"] else None),
                features=({k: (None if not np.isfinite(v) else round(float(v), 4))
                           for k, v in ana["values"].items()} if ana else None),
                abcd_grades=(ana["grades"] if ana else None),
                classify=cls_line)


# ============================================================
# 主入口
# ============================================================
def main() -> None:
    ap = argparse.ArgumentParser(description="终端版分割 Demo（Otsu vs U-Net 集成+TTA）")
    ap.add_argument("input", help="图像路径或目录")
    ap.add_argument("--out", default=str(OUTPUT_DIR / "cli_demo"), help="结果输出目录")
    ap.add_argument("--no-tta", action="store_true", help="关闭 TTA（只做原图前向）")
    ap.add_argument("--single-model", action="store_true", help="只用 unet_best（不集成）")
    ap.add_argument("--no-save", action="store_true", help="不落盘结果图")
    ap.add_argument("--no-gate", action="store_true", help="关闭质量门控（不输出 ABCD 与可信度）")
    args = ap.parse_args()

    src = Path(args.input)
    if not src.exists():
        raise SystemExit(f"输入不存在：{src}")
    exts = {".jpg", ".jpeg", ".png"}
    imgs = sorted([src]) if src.is_file() else \
        sorted(p for p in src.iterdir() if p.suffix.lower() in exts)
    if not imgs:
        raise SystemExit(f"目录里没有图像：{src}")

    load_model(use_bnd=not args.single_model)
    n_tta = 1 if args.no_tta else 5
    print(f"模式：集成x{len(MODELS)} + TTA{n_tta} | 共 {len(imgs)} 张 | 输出 {args.out}\n")

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = [process_one(p, out_dir, use_tta=not args.no_tta, save=not args.no_save,
                        use_gate=not args.no_gate)
            for p in imgs]

    # ---- 汇总 ----
    with_gt = [r for r in rows if r["iou"] is not None]
    print(f"\n{'=' * 64}")
    print(f"汇总：共 {len(rows)} 张，平均每张 {np.mean([r['unet_ms'] for r in rows]) / 1000:.2f} 秒")
    if with_gt:
        ious = [r["iou"] for r in with_gt]
        print(f"与医生标注的重合度：平均 {np.mean(ious) * 100:.1f}%，最低 {min(ious) * 100:.1f}%")
    else:
        print("这批图没有医生标注，只输出分割结果与分析。")

    # ---- 质量门控分档（有 GT 时顺便核对门控准不准）----
    if not args.no_gate:
        print(f"\n{'-' * 64}")
        print("分割可信度分布（可信 = 分得开、贴得准；警告 = 这张的数据别直接用）")
        for lv in ("警告", "注意", "可信", "无法判定"):
            sub = [r for r in rows if r["gate_level"] == lv]
            if not sub:
                continue
            line = f"  {lv}：{len(sub)} 张"
            gt_iou = [r["iou"] for r in sub if r["iou"] is not None]
            if gt_iou:
                bad = sum(1 for v in gt_iou if v < 0.5)
                line += f"（实际重合度平均 {np.mean(gt_iou) * 100:.0f}%，分坏的 {bad} 张）"
            print(line)
        gated = [r for r in rows if r["gate_level"] == "警告" and r["iou"] is not None]
        all_bad = [r for r in rows if r["iou"] is not None and r["iou"] < 0.5]
        if all_bad:
            hit = sum(1 for r in gated if r["iou"] < 0.5)
            print(f"  分坏的 {len(all_bad)} 张里，{hit} 张被门控提前标了警告")
        print("（以上全部数字的原始版本在 cli_demo_results.json 里）")

    if not args.no_save:
        (out_dir / "cli_demo_results.json").write_text(
            json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"明细已写入 {out_dir / 'cli_demo_results.json'}")


if __name__ == "__main__":
    main()
