"""
第 8 步（本周任务③）：PH2 跨数据集零样本测试

做什么
------
把 ISIC 2018 上训练好的 U-Net（unet_best.pth，best ep14）**不做任何微调**，直接拿去测
PH2 的 200 例，看域偏移到底让 IoU 掉多少，并按临床诊断三分类拆分。

口径（先说清楚）
--------------
- 尺寸：PH2 原图 765×572，**直接拉伸**到 256×256（与 ISIC 训练时同一策略），不 letterbox
- 掩膜：IMDxxx_lesion.bmp 是 0/255 二值图，>127 取前景；同步用最近邻缩到 256
- 阈值：预测概率 > 0.5 为前景（与 val 评估一致）
- 指标：IoU / Dice / HD95（256 空间像素）/ 面积比 预测÷GT
- 分组：Common Nevus 80 / Atypical Nevus 80 / Melanoma 40（PH2_dataset.xlsx 第 2~4 列 'X' 标记）

输出
----
    outputs/ph2_eval_metrics.csv       逐例指标
    outputs/ph2_eval_summary.json      分组汇总
    outputs/previews/ph2_domain_gap.png  分组对比柱状图（含 ISIC val 基线）
    outputs/previews/ph2_gallery.png    6 例示例（每类 2 例，四联图）

用法
----
    python src/08_ph2_eval.py
    python src/08_ph2_eval.py --thr 0.35 --limit 20   # 调试
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import openpyxl
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from configs.config import CHECKPOINT_DIR, IMG_SIZE, OUTPUT_DIR  # noqa: E402
from src.otsu_lib import iou_dice  # noqa: E402
from src.pipeline_utils import overlay_mask, read_image, to_3ch  # noqa: E402

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
PH2_ROOT = PROJECT_ROOT / "PH2Dataset"
PH2_IMG_DIR = PH2_ROOT / "PH2 Dataset images"
PH2_XLSX = PH2_ROOT / "PH2_dataset.xlsx"
PREVIEW_DIR = OUTPUT_DIR / "previews"

DIAGS = ["Common Nevus", "Atypical Nevus", "Melanoma"]
DIAG_CN = {"Common Nevus": "普通痣", "Atypical Nevus": "非典型痣", "Melanoma": "黑色素瘤"}

# ISIC val 上的成绩，做对照基线（来自 outputs/error_summary.json）
ISIC_BASELINE = {"iou": 0.8315, "dice": 0.9003}


# ============================================================
# 元数据：诊断三分类 + 专家不对称评分
# ============================================================
def parse_metadata(xlsx: Path) -> dict:
    """
    PH2_dataset.xlsx 前 13 行是图例块，第 13 行起是数据。
    列：0=Image Name, 1=Histological, 2=Common Nevus, 3=Atypical Nevus, 4=Melanoma('X' 独热),
        5=Asymmetry(0/1/2), 6~10=皮肤镜判据, 11~16=颜色
    """
    wb = openpyxl.load_workbook(xlsx, read_only=True)
    ws = wb.active
    rows = list(ws.iter_rows(values_only=True))
    meta = {}
    for r in rows[13:]:
        if not r or not r[0]:
            continue
        name = str(r[0]).strip()
        if not name.startswith("IMD"):
            continue
        diag = None
        for j, d in zip((2, 3, 4), DIAGS):
            if j < len(r) and r[j] == "X":
                diag = d
                break
        meta[name] = {"diag": diag or "Unknown",
                      "expert_asym": int(r[5]) if r[5] is not None else -1}
    wb.close()
    return meta


def list_pairs() -> list[tuple[str, Path, Path]]:
    """返回 [(IMDxxx, 图像路径, 掩膜路径)]，按名字排序保证可复现。"""
    pairs = []
    for d in sorted(p for p in PH2_IMG_DIR.iterdir() if p.is_dir()):
        name = d.name
        img = d / f"{name}_Dermoscopic_Image" / f"{name}.bmp"
        msk = d / f"{name}_lesion" / f"{name}_lesion.bmp"
        if img.exists() and msk.exists():
            pairs.append((name, img, msk))
    return pairs


# ============================================================
# 指标
# ============================================================
def _boundary(mask01: np.ndarray, k: int = 3) -> np.ndarray:
    m = (mask01 > 0).astype(np.uint8)
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    return (m - cv2.erode(m, ker)).astype(np.uint8)


def hd95(pred01: np.ndarray, gt01: np.ndarray) -> float:
    """95% 豪斯多夫距离（256 空间像素），与 06_error_analysis.py 同口径。"""
    pb, gb = _boundary(pred01), _boundary(gt01)
    if pb.sum() == 0 or gb.sum() == 0:
        return 0.0 if (pb.sum() == 0 and gb.sum() == 0) else float("nan")
    dt_g = cv2.distanceTransform(1 - gb, cv2.DIST_L2, 5)
    dt_p = cv2.distanceTransform(1 - pb, cv2.DIST_L2, 5)
    d = np.concatenate([dt_g[pb > 0], dt_p[gb > 0]])
    return float(np.percentile(d, 95))


def area_ratio(pred01, gt01) -> float:
    g = float((gt01 > 0).sum())
    return float((pred01 > 0).sum()) / g if g > 0 else float("nan")


# ============================================================
# 模型
# ============================================================
def load_model(ckpt_path: Path):
    import segmentation_models_pytorch as smp
    try:
        ck = torch.load(ckpt_path, map_location=DEVICE, weights_only=False)
    except TypeError:
        ck = torch.load(ckpt_path, map_location=DEVICE)
    model = smp.Unet(encoder_name=ck.get("encoder", "resnet34"),
                     encoder_weights=None, in_channels=3, classes=1).to(DEVICE)
    model.load_state_dict(ck["model"])
    model.eval()
    print(f"权重 {ckpt_path.name}  best_epoch={ck.get('epoch')}  "
          f"（ISIC val IoU {ck.get('val_iou'):.4f}）")
    return model


# ============================================================
# 出图
# ============================================================
def plot_domain_gap(stats: dict, out_path: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
    plt.rcParams["axes.unicode_minus"] = False

    BLUE, DEEP, MID, RED, GREY = "#1E4FA8", "#0E3F8C", "#3D7BD9", "#D9534F", "#8B97A8"

    groups = [("ISIC val\n(同域)", stats["isic_val"]["iou"], stats["isic_val"]["dice"], GREY),
              ("PH2 全部\n(n=200)", stats["overall"]["iou"], stats["overall"]["dice"], DEEP)]
    for d in DIAGS:
        s = stats["by_diag"][d]
        groups.append((f"{DIAG_CN[d]}\n(n={s['n']})", s["iou"], s["dice"], BLUE if d != "Melanoma" else RED))

    labels = [g[0] for g in groups]
    ious = [g[1] for g in groups]
    dices = [g[2] for g in groups]
    colors = [g[3] for g in groups]

    fig, ax = plt.subplots(figsize=(9.6, 4.6), dpi=200)
    x = np.arange(len(groups))
    w = 0.36
    b1 = ax.bar(x - w / 2, ious, w, color=colors, alpha=0.95, label="IoU", edgecolor="white")
    b2 = ax.bar(x + w / 2, dices, w, color=colors, alpha=0.45, label="Dice", edgecolor="white")
    for bars in (b1, b2):
        for r in bars:
            ax.text(r.get_x() + r.get_width() / 2, r.get_height() + 0.012,
                    f"{r.get_height():.2f}", ha="center", fontsize=9.5, color="#222222")
    ax.axhline(ISIC_BASELINE["iou"], color=GREY, ls=":", lw=1.2)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=10)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("IoU / Dice", fontsize=11)
    ax.set_title("PH2 零样本测试：同一模型、不做微调，跨数据集性能", fontsize=13, color=DEEP, pad=12)
    ax.legend(fontsize=10, frameon=False, loc="lower left", ncol=2)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.25, ls=":")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"分组对比图 -> {out_path}")


def _strip(text: str, w: int, h: int = 20) -> np.ndarray:
    s = np.full((h, w, 3), 255, np.uint8)
    cv2.putText(s, text, (5, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (30, 30, 30), 1, cv2.LINE_AA)
    return s


def build_gallery(samples, out_path: Path):
    """每行 4 格：原图+双轮廓 / GT / 预测叠加 / 概率热图。"""
    rows = []
    for s in samples:
        img, gt, pred, prob_u8 = s["img"], s["gt"], s["pred"], s["prob"]
        c1 = img.copy()
        for m, col in ((gt, (60, 200, 90)), (pred, (255, 70, 70))):
            cnts, _ = cv2.findContours((m > 0).astype(np.uint8), cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(c1, cnts, -1, col, 2)
        c1 = np.vstack([_strip(f"{s['name']} {s['diag_en']} IoU={s['iou']:.2f} "
                               f"ratio={s['area_ratio']:.2f}", img.shape[1]), c1])
        c2 = np.vstack([_strip("GT mask", img.shape[1]), to_3ch(gt)])
        c3 = np.vstack([_strip("pred (red) vs GT (green)", img.shape[1]),
                        overlay_mask(img, pred)])
        heat = cv2.cvtColor(cv2.applyColorMap(prob_u8, cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)
        c4 = np.vstack([_strip("probability map", img.shape[1]), heat])
        sep = np.full((c1.shape[0], 6, 3), 255, np.uint8)
        rows.append(np.hstack([c1, sep, c2, sep, c3, sep, c4]))
    gal = np.vstack(rows)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), cv2.cvtColor(gal, cv2.COLOR_RGB2BGR))
    print(f"示例图集 -> {out_path}  ({gal.shape[1]}x{gal.shape[0]})")


# ============================================================
# 主流程
# ============================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--thr", type=float, default=0.5)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    meta = parse_metadata(PH2_XLSX)
    pairs = list_pairs()
    if args.limit:
        pairs = pairs[: args.limit]
    missing = [n for n, _, _ in pairs if n not in meta]
    print("=" * 70)
    print(f"PH2 零样本测试 | 图像 {len(pairs)} 例 | 阈值 {args.thr} | device={DEVICE}")
    if missing:
        print(f"[警告] {len(missing)} 例无诊断标注，按 Unknown 计入：{missing[:5]}")
    n_by = {d: sum(1 for n, _, _ in pairs if meta.get(n, {}).get("diag") == d) for d in DIAGS}
    print(f"分组：{ {DIAG_CN[d]: n_by[d] for d in DIAGS} }")
    print("=" * 70)

    model = load_model(CHECKPOINT_DIR / "unet_best.pth")

    records, samples = [], []
    batch_imgs, batch_meta = [], []

    def flush():
        if not batch_imgs:
            return
        x = torch.from_numpy(np.stack(batch_imgs)).permute(0, 3, 1, 2).float().div(255).to(DEVICE)
        with torch.no_grad():
            probs = torch.sigmoid(model(x))[:, 0].float().cpu().numpy()
        for k, (name, diag, gt) in enumerate(batch_meta):
            prob = probs[k]
            pred = (prob > args.thr).astype(np.uint8)
            img = (batch_imgs[k]).astype(np.uint8)
            iou, dice = iou_dice(pred, gt)
            rec = dict(name=name, diag=diag, iou=iou, dice=dice,
                       hd95=hd95(pred, gt), area_ratio=area_ratio(pred, gt),
                       gt_area=float(gt.mean()), pred_area=float(pred.mean()),
                       gt_touch_border=int(gt[0].any() or gt[-1].any() or
                                           gt[:, 0].any() or gt[:, -1].any()),
                       expert_asym=meta.get(name, {}).get("expert_asym", -1))
            records.append(rec)
            samples.append(dict(name=name, diag_en=DIAG_CN.get(diag, diag), img=img, gt=gt,
                                pred=pred, prob=(prob * 255).round().astype(np.uint8),
                                iou=iou, area_ratio=rec["area_ratio"]))
        batch_imgs.clear()
        batch_meta.clear()

    for i, (name, img_path, msk_path) in enumerate(pairs, 1):
        img = read_image(img_path)
        msk = cv2.imread(str(msk_path), cv2.IMREAD_GRAYSCALE)
        if msk is None:
            print(f"  [跳过] 掩膜读失败 {name}")
            continue
        gt = (msk > 127).astype(np.uint8)
        # 统一拉伸到 256×256（与 ISIC 训练一致），掩膜最近邻
        img_r = cv2.resize(img, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_LINEAR)
        gt_r = cv2.resize(gt, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_NEAREST)
        batch_imgs.append(img_r)
        batch_meta.append((name, meta.get(name, {}).get("diag", "Unknown"), gt_r))
        if len(batch_imgs) >= args.batch_size:
            flush()
        if i % 50 == 0:
            print(f"  {i}/{len(pairs)}")
    flush()

    # ---- 逐例表 ----
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = OUTPUT_DIR / "ph2_eval_metrics.csv"
    fields = ["name", "diag", "iou", "dice", "hd95", "area_ratio",
              "gt_area", "pred_area", "gt_touch_border", "expert_asym"]
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in records:
            w.writerow({k: (round(r[k], 4) if isinstance(r[k], float) else r[k]) for k in fields})
    print(f"\n逐例指标 -> {csv_path}")

    # ---- 汇总 ----
    def agg(sel):
        a = np.array([r["iou"] for r in sel], dtype=np.float32)
        d = np.array([r["dice"] for r in sel], dtype=np.float32)
        h = np.array([r["hd95"] for r in sel], dtype=np.float32)
        ar = np.array([r["area_ratio"] for r in sel], dtype=np.float32)
        ga = np.array([r["gt_area"] for r in sel], dtype=np.float32)
        edge = np.array([r["gt_touch_border"] for r in sel], dtype=bool)
        h_free = h[~edge]
        return {"n": len(sel),
                "iou": round(float(a.mean()), 4), "iou_std": round(float(a.std()), 4),
                "dice": round(float(d.mean()), 4),
                "hd95": round(float(np.nanmean(h)), 2),
                "hd95_median": round(float(np.nanmedian(h)), 2),
                # 不贴边子集的 HD95：贴边样本的 GT 边界沿图像边框走，HD95 会被虚高
                "hd95_noedge_mean": round(float(np.nanmean(h_free)), 2) if h_free.size else None,
                "hd95_noedge_median": round(float(np.nanmedian(h_free)), 2) if h_free.size else None,
                "n_gt_touch_border": int(edge.sum()),
                "area_ratio": round(float(np.nanmean(ar)), 4),
                "iou_p10": round(float(np.percentile(a, 10)), 4),
                "fail_rate_iou50": round(float((a < 0.5).mean() * 100), 1),
                # GT 铺满图像（>80% 面积）的例数：多为放大裁切样本
                "n_gt_over80pct": int((ga > 0.8).sum())}

    stats = {"isic_val": dict(ISIC_BASELINE, note="同域基线，来自 outputs/error_summary.json"),
             "overall": agg(records),
             "by_diag": {d: agg([r for r in records if r["diag"] == d]) for d in DIAGS}}
    stats["delta_ph2_minus_isic"] = {
        "iou": round(stats["overall"]["iou"] - stats["isic_val"]["iou"], 4),
        "dice": round(stats["overall"]["dice"] - stats["isic_val"]["dice"], 4),
    }

    print("\n" + "=" * 86)
    print(f"{'分组':14s} {'n':>4s} {'IoU':>7s} {'Dice':>7s} {'HD95均':>7s} {'HD95中':>7s} "
          f"{'不贴边中':>8s} {'贴边数':>6s} {'面积比':>7s} {'IoU<0.5':>8s}")
    for k, s in [("ISIC val(同域)", stats["isic_val"]), ("PH2 全部", stats["overall"])] + \
                [(DIAG_CN[d], stats["by_diag"][d]) for d in DIAGS]:
        def _fmt(key, w=7, prec=2):
            v = s.get(key)
            return f"{v:{w}.{prec}f}" if isinstance(v, (int, float)) else "—".rjust(w)
        ne_m = s.get("hd95_noedge_median")
        ne_s = f"{ne_m:8.2f}" if isinstance(ne_m, (int, float)) else "—".rjust(8)
        print(f"{k:14s} {s.get('n', 519):4d} {s['iou']:7.3f} {s['dice']:7.3f} "
              f"{_fmt('hd95')} {_fmt('hd95_median')} {ne_s} "
              f"{s.get('n_gt_touch_border', 0):6d} "
              f"{_fmt('area_ratio', 7, 3)} {s.get('fail_rate_iou50', 2.9):7.1f}%")
    dl = stats["delta_ph2_minus_isic"]
    print(f"\n跨数据集差值（PH2 − ISIC val）：IoU {dl['iou']:+.3f}，Dice {dl['dice']:+.3f}")
    print("注：HD95 在 GT 贴边的样本上会被虚高（边界沿图像边框走），'不贴边中'为剔除贴边样本后的中位数")
    print("=" * 86)

    with open(OUTPUT_DIR / "ph2_eval_summary.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)
    print(f"汇总 -> {OUTPUT_DIR / 'ph2_eval_summary.json'}")

    plot_domain_gap(stats, PREVIEW_DIR / "ph2_domain_gap.png")

    # ---- 示例图集：每类挑 1 好 1 差 ----
    picked = []
    for d in DIAGS:
        sel = [s for s in samples if s["diag_en"] == DIAG_CN[d]]
        if not sel:
            continue
        sel.sort(key=lambda s: s["iou"])
        picked.append(sel[len(sel) // 2] if len(sel) < 4 else sel[int(len(sel) * 0.85)])  # 较好的一例
        picked.append(sel[0])                                                            # 最差的一例
    build_gallery(picked[:8], PREVIEW_DIR / "ph2_gallery.png")


if __name__ == "__main__":
    main()
