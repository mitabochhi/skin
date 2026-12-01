"""
第 6 步（本周任务①）：失败案例误差分析 + 决策阈值实验

做三件事
--------
1. U-Net 在 val(519 张) 上逐张评估，落盘逐样本指标
   outputs/unet_metrics_val.csv
   字段：IoU / Dice / HD95 / GT 面积 / 预测面积 / 面积比
        + 4 类归因的量化代理指标（对比度、边界梯度、毛发纹理、墨水/直尺）

2. 捞出 IoU < 0.5 的失败案例 → 自动归因分组
   outputs/failure_cases.csv           （auto_tag 自动判定，manual_tag 列留给人工复核）
   outputs/previews/failure_gallery.png（失败案例四联图集，汇报直接用）

3. 决策阈值实验 0.25~0.60
   outputs/threshold_sweep.csv + outputs/previews/threshold_sweep.png
   看"降低阈值能不能把浅色病变外周的色素纹路收回来"

用法
----
    python src/06_error_analysis.py                  # 全流程（GPU 十几秒）
    python src/06_error_analysis.py --topk 8         # 图集里放多少例
    python src/06_error_analysis.py --fail-iou 0.5   # 失败判定阈值
    python src/06_error_analysis.py --calibrate      # 只打印代理指标分布，不写文件
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from configs.config import CHECKPOINT_DIR, OUTPUT_DIR, RANDOM_SEED  # noqa: E402
from src.otsu_lib import iou_dice  # noqa: E402
from src.pipeline_utils import overlay_mask, read_image, to_3ch  # noqa: E402

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

PREVIEW_DIR = OUTPUT_DIR / "previews"

# 主阈值 / 备选阈值（demo 里观察到的"平滑凸包"问题，用小阈值把外周纹路收回来）
MAIN_THR = 0.50
ALT_THR = 0.35
SWEEP_THRS = [0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60]

# ---- 归因代理指标的判定阈值（按 --calibrate 打印的 val 分位数定，见 summary.json）----
RULE = {
    "ink_ratio": 0.012,      # 蓝紫墨水像素占比 > 1.2%（≈p95）→ 外加干扰
    "ruler_lines": 2,        # 长直灰白线段 >= 2 条 → 直尺
    "hair_ratio": 0.06,      # 病灶区内暗细线（毛发）占比 > 6%（≈p80）→ 毛发遮挡
    "contrast": 20.0,        # 病灶与周围皮肤 Lab-L 亮度差 < 20（<p25）→ 浅色病变
    "boundary_grad": 15.0,   # GT 边界带上梯度均值 < 15（<p25）→ 边界模糊
}

TAGS = {
    "hair": "毛发遮挡",
    "blur": "边界模糊",
    "faint": "浅色病变",
    "artifact": "外加干扰",
    "other": "其他(形态复杂)",
}


# ============================================================
# 模型
# ============================================================
def load_model(ckpt_path: Path):
    import segmentation_models_pytorch as smp
    try:
        ck = torch.load(ckpt_path, map_location=DEVICE, weights_only=False)
    except TypeError:                                  # 老版本 torch 没有该参数
        ck = torch.load(ckpt_path, map_location=DEVICE)

    model = smp.Unet(encoder_name=ck.get("encoder", "resnet34"),
                     encoder_weights=None, in_channels=3, classes=1).to(DEVICE)
    model.load_state_dict(ck["model"])
    model.eval()
    print(f"权重 {ckpt_path.name}  best_epoch={ck.get('epoch')}  val_iou={ck.get('val_iou'):.4f}")
    return model


# ============================================================
# 全量推理：一次拿到概率图，后面阈值怎么扫都不用重新跑模型
# ============================================================
@torch.no_grad()
def infer_all(model, ds, batch_size: int = 16):
    dl = DataLoader(ds, batch_size=batch_size, shuffle=False,
                    num_workers=2, pin_memory=torch.cuda.is_available())
    probs, gts, stems = [], [], []
    for img, mask, stem in dl:
        logits = model(img.to(DEVICE, non_blocking=True))
        p = torch.sigmoid(logits)[:, 0].float().cpu().numpy()
        probs.append((p * 255.0).round().astype(np.uint8))   # 概率量化到 0-255，省内存
        gts.append((mask[:, 0].numpy() > 0.5).astype(np.uint8))
        stems.extend(list(stem))
    return np.concatenate(probs), np.concatenate(gts), stems


# ============================================================
# 掩膜指标
# ============================================================
def _boundary(mask01: np.ndarray, k: int = 3) -> np.ndarray:
    m = (mask01 > 0).astype(np.uint8)
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    return (m - cv2.erode(m, ker)).astype(np.uint8)


def hd95_assd(pred01: np.ndarray, gt01: np.ndarray):
    """95% 豪斯多夫距离 + 平均表面距离（对边界误差敏感，正是 IoU 的盲区）。"""
    pb, gb = _boundary(pred01), _boundary(gt01)
    if pb.sum() == 0 or gb.sum() == 0:
        if pb.sum() == 0 and gb.sum() == 0:
            return 0.0, 0.0
        return float(np.nan), float(np.nan)
    dt_g = cv2.distanceTransform(1 - gb, cv2.DIST_L2, 5)
    dt_p = cv2.distanceTransform(1 - pb, cv2.DIST_L2, 5)
    d = np.concatenate([dt_g[pb > 0], dt_p[gb > 0]])
    return float(np.percentile(d, 95)), float(d.mean())


def area_ratio(pred01: np.ndarray, gt01: np.ndarray) -> float:
    g = float((gt01 > 0).sum())
    return float((pred01 > 0).sum()) / g if g > 0 else float("nan")


# ============================================================
# 4 类归因的量化代理指标
# ============================================================
def lesion_proxies(img_rgb: np.ndarray, gt01: np.ndarray) -> dict:
    """
    纯图像处理代理量，用来把"肉眼分类"变成可复现的数字：

    contrast       病灶内 vs 周围皮肤的 Lab-L 亮度差  → 小 = 浅色病变
    boundary_grad  GT 边界带上的梯度均值            → 小 = 边界模糊
    hair_ratio     病灶区内黑色细线（黑帽变换）占比   → 大 = 毛发遮挡
    ink_ratio      蓝紫色高饱和像素占比             → 大 = 墨水标记
    ruler_lines    长直灰白线段条数                 → 多 = 直尺/标尺
    """
    gt_b = gt01 > 0
    out = dict(contrast=np.nan, boundary_grad=np.nan, hair_ratio=0.0,
               ink_ratio=0.0, ruler_lines=0)

    h, w = gt01.shape
    k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    k5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    k15 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))

    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    lab_l = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2LAB)[..., 0].astype(np.float32)
    gray_f = cv2.GaussianBlur(gray, (3, 3), 0).astype(np.float32)

    # ---- 对照度与边界梯度（需要 GT 非空）----
    if gt_b.sum() > 20:
        inner = cv2.erode(gt_b.astype(np.uint8), k5).astype(bool)
        ring = (cv2.dilate(gt_b.astype(np.uint8), k15) > 0) & \
               (cv2.dilate(gt_b.astype(np.uint8), k3) == 0)
        if inner.sum() > 10 and ring.sum() > 10:
            out["contrast"] = float(abs(lab_l[inner].mean() - lab_l[ring].mean()))

        gx = cv2.Sobel(gray_f, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray_f, cv2.CV_32F, 0, 1, ksize=3)
        mag = cv2.magnitude(gx, gy)
        band = (cv2.dilate(gt_b.astype(np.uint8), k3) > 0) & (inner == False)  # noqa: E712
        if band.sum() > 10:
            out["boundary_grad"] = float(mag[band].mean())

    # ---- 毛发：黑帽变换抓暗色细线，只统计病灶外接矩形内 ----
    bh = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT,
                          cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    hair = (bh > 22).astype(np.uint8)
    ys, xs = np.where(gt_b)
    if len(ys) > 0:
        y0, y1 = max(ys.min() - 8, 0), min(ys.max() + 8, h)
        x0, x1 = max(xs.min() - 8, 0), min(xs.max() + 8, w)
        roi = hair[y0:y1, x0:x1]
        out["hair_ratio"] = float(roi.mean()) if roi.size else 0.0

    # ---- 墨水标记：蓝/紫高饱和 ----
    hsv = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2HSV)
    ink = ((hsv[..., 0] > 100) & (hsv[..., 0] < 165) &
           (hsv[..., 1] > 90) & (hsv[..., 2] > 40))
    out["ink_ratio"] = float(ink.mean())

    # ---- 直尺：Canny + Hough 找长直灰白线段 ----
    edges = cv2.Canny(gray, 50, 150, apertureSize=3)
    min_len = 0.55 * min(h, w)
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=70,
                            minLineLength=int(min_len), maxLineGap=6)
    n_ruler = 0
    if lines is not None:
        # 不同 OpenCV 版本返回 (N,1,4) 或 (N,4)，统一拍平成 (N,4)
        for x1_, y1_, x2_, y2_ in np.asarray(lines).reshape(-1, 4):
            n = max(int(np.hypot(x2_ - x1_, y2_ - y1_)), 1)
            ts = np.linspace(0, 1, n)
            xs_ = (x1_ + (x2_ - x1_) * ts).astype(int).clip(0, w - 1)
            ys_ = (y1_ + (y2_ - y1_) * ts).astype(int).clip(0, h - 1)
            hs, ss, vs = hsv[ys_, xs_, 0], hsv[ys_, xs_, 1], hsv[ys_, xs_, 2]
            neutral_bright = (ss < 55) & (vs > 165)
            if neutral_bright.mean() > 0.6:
                n_ruler += 1
    out["ruler_lines"] = int(n_ruler)
    return out


def auto_tag(p: dict) -> str:
    """按优先级给一张失败样本打归因标签（人工可改）。"""
    if p["ink_ratio"] > RULE["ink_ratio"] or p["ruler_lines"] >= RULE["ruler_lines"]:
        return "artifact"
    if p["hair_ratio"] > RULE["hair_ratio"]:
        return "hair"
    if p["contrast"] == p["contrast"] and p["contrast"] < RULE["contrast"]:
        return "faint"
    if p["boundary_grad"] == p["boundary_grad"] and p["boundary_grad"] < RULE["boundary_grad"]:
        return "blur"
    return "other"


# ============================================================
# 可视化
# ============================================================
def _contour_img(img_rgb: np.ndarray, gt01, pred01, gt_color=(60, 200, 90),
                 pred_color=(255, 70, 70)) -> np.ndarray:
    """原图 + GT 轮廓（绿）+ 预测轮廓（红），最直观的对照。"""
    out = img_rgb.copy()
    for m, color in ((gt01, gt_color), (pred01, pred_color)):
        if m is not None and (m > 0).any():
            cnts, _ = cv2.findContours((m > 0).astype(np.uint8),
                                       cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(out, cnts, -1, color, 2)
    return out


def _overlay_contour(img_rgb: np.ndarray, gt01, pred01) -> np.ndarray:
    """预测半透明填充 + 预测轮廓（红）+ GT 轮廓（绿），填充和边界都看得清。"""
    out = overlay_mask(img_rgb, (pred01 > 0).astype(np.uint8))
    return _contour_img(out, gt01, pred01)


def _label_strip(text: str, w: int, h: int = 20) -> np.ndarray:
    """纯 ASCII 标签条，避免 cv2.putText 不支持中文的问题。"""
    strip = np.full((h, w, 3), 255, np.uint8)
    cv2.putText(strip, text, (6, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (30, 30, 30), 1,
                cv2.LINE_AA)
    return strip


def build_gallery(rows, img_map, prob_map, out_path: Path, alt_thr: float = ALT_THR):
    """
    每行 5 格：原图+双轮廓 / GT / 预测@0.5 / 预测@0.35 / 概率热图
    """
    cells_rows = []
    for i, r in enumerate(rows, 1):
        stem, gt, prob01 = r["stem"], r["gt"], r["prob"].astype(np.float32) / 255.0
        img = img_map[stem]
        pred_main = (prob01 > MAIN_THR).astype(np.uint8)
        pred_alt = (prob01 > alt_thr).astype(np.uint8)

        c1 = _contour_img(img, gt, pred_main)
        c1 = np.vstack([_label_strip(
            f"case {i}  IoU={r['iou']:.2f}  Dice={r['dice']:.2f}  tag={r['tag_en']}", img.shape[1]), c1])

        c2 = np.vstack([_label_strip("GT mask", img.shape[1]), to_3ch(gt)])
        c3 = np.vstack([_label_strip(f"pred > {MAIN_THR:.2f}", img.shape[1]),
                        _overlay_contour(img, gt, pred_main)])
        c4 = np.vstack([_label_strip(f"pred > {alt_thr:.2f}", img.shape[1]),
                        _overlay_contour(img, gt, pred_alt)])

        heat = cv2.applyColorMap((np.clip(prob01, 0, 1) * 255).astype(np.uint8),
                                 cv2.COLORMAP_JET)
        heat = cv2.cvtColor(heat, cv2.COLOR_BGR2RGB)
        c5 = np.vstack([_label_strip("probability map", img.shape[1]), heat])

        sep = np.full((c1.shape[0], 6, 3), 255, np.uint8)
        cells_rows.append(np.hstack([c1, sep, c2, sep, c3, sep, c4, sep, c5]))

    gallery = np.vstack(cells_rows)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), cv2.cvtColor(gallery, cv2.COLOR_RGB2BGR))
    print(f"失败案例图集 -> {out_path}  ({gallery.shape[1]}x{gallery.shape[0]})")


def plot_sweep(sweep_rows, out_path: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
    plt.rcParams["axes.unicode_minus"] = False

    BLUE, DEEP, MID, RED, GREY = "#1E4FA8", "#0E3F8C", "#3D7BD9", "#D9534F", "#8B97A8"
    thr = [r["thr"] for r in sweep_rows]
    iou = [r["iou"] for r in sweep_rows]
    dice = [r["dice"] for r in sweep_rows]
    hd = [r["hd95"] for r in sweep_rows]
    ar = [r["area_ratio"] for r in sweep_rows]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), dpi=200)

    # ---- 左图：IoU / Dice 随阈值 ----
    ax = axes[0]
    ax.plot(thr, iou, "-o", color=BLUE, lw=2.4, ms=5, label="IoU")
    ax.plot(thr, dice, "-s", color=MID, lw=2.4, ms=5, label="Dice")
    lo, hi = min(iou + dice), max(iou + dice)
    ax.set_ylim(lo - 0.010, hi + 0.012)
    for t, c in ((MAIN_THR, GREY), (ALT_THR, RED)):
        ax.axvline(t, color=c, ls=":", lw=1.2)
        i_val = iou[thr.index(t)]
        ax.text(t, hi + 0.010, f" {t:.2f}\n IoU {i_val:.4f}",
                ha="center" if t == ALT_THR else "right",
                va="top", fontsize=9, color=DEEP if c == GREY else RED)
    ax.set_xlabel("决策阈值", fontsize=11)
    ax.set_ylabel("平均 IoU / Dice", fontsize=11)
    ax.set_title("阈值对重叠度的影响", fontsize=12.5, color=DEEP)
    ax.grid(alpha=0.25, ls=":")
    ax.legend(fontsize=10, frameon=False, loc="upper right")

    # ---- 右图：面积比（左轴）+ HD95（右轴）----
    ax = axes[1]
    l1, = ax.plot(thr, ar, "-^", color=RED, lw=2.4, ms=5, label="面积比 预测/GT")
    ax.axhline(1.0, color=GREY, ls="--", lw=1.0)
    ax.set_xlabel("决策阈值", fontsize=11)
    ax.set_ylabel("面积比 预测/GT", fontsize=11, color=RED)
    ax.tick_params(axis="y", labelcolor=RED)
    ax.set_ylim(0.94, 1.16)
    ax2 = ax.twinx()
    l2, = ax2.plot(thr, hd, "-d", color=MID, lw=2.4, ms=5, label="HD95 (像素)")
    ax2.set_ylabel("HD95 (像素)", fontsize=11, color="#2C6BAA")
    ax2.tick_params(axis="y", labelcolor="#2C6BAA")
    ax.set_title("阈值对面积与边界误差的影响", fontsize=12.5, color=DEEP)
    ax.grid(alpha=0.25, ls=":")
    ax.legend([l1, l2], [l1.get_label(), l2.get_label()],
              fontsize=10, frameon=False, loc="upper center")

    for a in (axes[0], ax):
        a.spines["top"].set_visible(False)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"阈值曲线 -> {out_path}")


def plot_attribution(band_counts: dict, out_path: Path):
    """各失败带的归因占比横向堆叠柱状图（band_counts: {band_name: {tag_cn: n}}）。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
    plt.rcParams["axes.unicode_minus"] = False

    DEEP, BLUE, MID, RED, GREY = "#0E3F8C", "#1E4FA8", "#3D7BD9", "#D9534F", "#8B97A8"
    tag_order = ["浅色病变", "毛发遮挡", "边界模糊", "外加干扰", "其他(形态复杂)"]
    colors = [BLUE, MID, "#7FA8E0", RED, GREY]

    bands = list(band_counts.keys())
    fig, ax = plt.subplots(figsize=(9, 2.6 + 1.0 * len(bands)), dpi=200)
    bar_h = 0.55
    y_base = 0.0
    yticks, ylabels = [], []
    for b in bands:
        n = band_counts[b]
        total = sum(n.values())
        left = 0.0
        for tag, c in zip(tag_order, colors):
            v = n.get(tag, 0)
            if v == 0:
                continue
            pct = v / total * 100
            ax.barh(y_base, pct, left=left, height=bar_h, color=c, edgecolor="white")
            # 段太窄放不下全名：>=25% 写全名，6%~25% 只写百分比，更小的不写字（靠图例）
            if pct >= 25:
                label = f"{tag} {v}张 ({pct:.0f}%)"
                fs, col = 9.5, "white"
            elif pct >= 6:
                label, fs, col = f"{pct:.0f}%", 9.0, "white"
            else:
                label, fs, col = None, 9.0, "white"
            if label:
                ax.text(left + pct / 2, y_base, label,
                        ha="center", va="center", fontsize=fs, color=col, fontweight="bold")
            left += pct
        yticks.append(y_base)
        ylabels.append(f"{b}  n={total}")
        y_base -= 1.0

    ax.set_yticks(yticks)
    ax.set_yticklabels(ylabels, fontsize=11)
    ax.set_xlim(0, 100)
    ax.set_xlabel("占比 (%)", fontsize=11)
    ax.set_title("U-Net 失败样本归因分布（按图像处理代理量自动判定）",
                 fontsize=12.5, color=DEEP, pad=10)
    ax.spines[["top", "right", "left"]].set_visible(False)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(facecolor=c, label=t) for t, c in zip(tag_order, colors)],
              loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=5,
              frameon=False, fontsize=10)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"归因占比图 -> {out_path}")


# ============================================================
# 主流程
# ============================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fail-iou", type=float, default=0.5, help="失败判定 IoU 阈值")
    ap.add_argument("--topk", type=int, default=8, help="图集展示多少例失败样本")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--calibrate", action="store_true", help="只打印代理指标分布")
    args = ap.parse_args()

    from src.dataset import ISICDataset

    ds = ISICDataset(split="val", augment_flag=False)
    print("=" * 70)
    print(f"失败案例误差分析 | val={len(ds)} | device={DEVICE} | seed={RANDOM_SEED}")
    print("=" * 70)

    model = load_model(CHECKPOINT_DIR / "unet_best.pth")
    probs, gts, stems = infer_all(model, ds, args.batch_size)
    print(f"推理完成：probs={probs.shape}  gts={gts.shape}")

    # 概率图缓存：后续 07 特征量化直接复用，不必重复跑模型（约 34MB）
    np.save(OUTPUT_DIR / "unet_probs_val.npy", probs)
    (OUTPUT_DIR / "val_stems.txt").write_text("\n".join(stems), encoding="utf-8")
    print(f"概率缓存 -> {OUTPUT_DIR / 'unet_probs_val.npy'}")

    # ---- 逐样本指标 + 代理量 ----
    records = []
    for i, stem in enumerate(stems):
        img = read_image(ds.image_dir / f"{stem}.jpg")
        if img.shape[:2] != gts[i].shape:
            img = cv2.resize(img, (gts[i].shape[1], gts[i].shape[0]))
        prob01 = probs[i].astype(np.float32) / 255.0
        pred = (prob01 > MAIN_THR).astype(np.uint8)
        iou, dice = iou_dice(pred, gts[i])
        hd, assd = hd95_assd(pred, gts[i])
        px = lesion_proxies(img, gts[i])
        rec = dict(stem=stem, iou=iou, dice=dice, hd95=hd, assd=assd,
                   gt_area=float(gts[i].mean()), pred_area=float(pred.mean()),
                   area_ratio=area_ratio(pred, gts[i]), **px)
        records.append(rec)
        if (i + 1) % 100 == 0:
            print(f"  {i + 1}/{len(stems)}")

    ious = np.array([r["iou"] for r in records])
    print(f"\nval 平均 IoU={ious.mean():.4f}  Dice={np.mean([r['dice'] for r in records]):.4f}  "
          f"HD95={np.nanmean([r['hd95'] for r in records]):.2f}px  "
          f"面积比={np.nanmean([r['area_ratio'] for r in records]):.3f}")

    # ---- 代理指标分布（校准时用）----
    print("\n代理指标分布（全体 val）：")
    for key in ["contrast", "boundary_grad", "hair_ratio", "ink_ratio"]:
        v = np.array([r[key] for r in records], dtype=np.float32)
        v = v[~np.isnan(v)]
        print(f"  {key:14s} p10={np.percentile(v,10):7.2f} p25={np.percentile(v,25):7.2f} "
              f"p50={np.percentile(v,50):7.2f} p75={np.percentile(v,75):7.2f} "
              f"p90={np.percentile(v,90):7.2f} p95={np.percentile(v,95):7.2f}")
    print(f"  ruler_lines    >0 的比例 = "
          f"{np.mean([r['ruler_lines'] > 0 for r in records]):.3f}  "
          f">=2 的比例 = {np.mean([r['ruler_lines'] >= 2 for r in records]):.3f}")

    if args.calibrate:
        return

    # ---- 写逐样本指标 ----
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    met_csv = OUTPUT_DIR / "unet_metrics_val.csv"
    fields = ["stem", "iou", "dice", "hd95", "assd", "gt_area", "pred_area", "area_ratio",
              "contrast", "boundary_grad", "hair_ratio", "ink_ratio", "ruler_lines"]
    with open(met_csv, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in records:
            w.writerow({k: (round(r[k], 4) if isinstance(r[k], float) else r[k]) for k in fields})
    print(f"\n逐样本指标 -> {met_csv}")

    # ---- 失败案例 + 归因 ----
    # 给所有样本打标签，然后按两个 IoU 带统计：
    #   严重失败  IoU < 0.5（分割明显错）
    #   次优样本  0.5 <= IoU < 0.7（能用但边界差，样本多、统计更有说服力）
    for r in records:
        r["tag"] = auto_tag(r)

    severe = [r for r in records if r["iou"] < 0.5]
    moderate = [r for r in records if 0.5 <= r["iou"] < 0.7]
    fails = [r for r in records if r["iou"] < args.fail_iou]
    fails.sort(key=lambda r: r["iou"])

    tag_en = {"hair": "hair", "blur": "blur", "faint": "faint",
              "artifact": "artifact", "other": "other"}
    fail_csv = OUTPUT_DIR / "failure_cases.csv"
    with open(fail_csv, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["stem", "band", "iou", "dice", "hd95", "area_ratio", "contrast",
                    "boundary_grad", "hair_ratio", "ink_ratio", "ruler_lines",
                    "auto_tag", "manual_tag"])
        for band, sel in (("severe(IoU<0.5)", severe), ("moderate(0.5-0.7)", moderate)):
            for r in sorted(sel, key=lambda x: x["iou"]):
                w.writerow([r["stem"], band, round(r["iou"], 4), round(r["dice"], 4),
                            round(r["hd95"], 2), round(r["area_ratio"], 3),
                            round(r["contrast"], 2), round(r["boundary_grad"], 2),
                            round(r["hair_ratio"], 4), round(r["ink_ratio"], 4),
                            r["ruler_lines"], TAGS[r["tag"]], ""])
    print(f"失败案例清单 -> {fail_csv}  （manual_tag 列可人工复核后覆写）")

    band_counts = {}
    for band, sel in (("严重失败 IoU<0.5", severe), ("次优样本 IoU 0.5~0.7", moderate)):
        band_counts[band] = {TAGS[k]: sum(1 for r in sel if r["tag"] == k) for k in TAGS}

    print(f"\n严重失败 {len(severe)}/{len(records)} = {len(severe)/len(records)*100:.1f}%  |  "
          f"次优 0.5~0.7 共 {len(moderate)} 张")
    for band, n in band_counts.items():
        total = sum(n.values())
        print(f"  [{band}] n={total}")
        for k in TAGS:
            c = n[TAGS[k]]
            pct = c / max(total, 1) * 100
            print(f"    {TAGS[k]:10s} {c:3d} 张  {pct:5.1f}%  {'#' * int(pct/2)}")

    plot_attribution(band_counts, PREVIEW_DIR / "attribution_bars.png")

    # ---- 图集 ----
    img_map = {r["stem"]: read_image(ds.image_dir / f"{r['stem']}.jpg") for r in fails[:args.topk]}
    idx = {s: i for i, s in enumerate(stems)}
    rows = []
    for r in fails[:args.topk]:
        rows.append(dict(stem=r["stem"], iou=r["iou"], dice=r["dice"],
                         gt=gts[idx[r["stem"]]],
                         prob=probs[idx[r["stem"]]],
                         tag_en=tag_en[r["tag"]]))
    build_gallery(rows, img_map, probs, PREVIEW_DIR / "failure_gallery.png")

    # ---- 阈值实验 ----
    sweep = []
    for t in SWEEP_THRS:
        ious_t, dices_t, hds_t, ars_t = [], [], [], []
        for i in range(len(records)):
            pred = (probs[i].astype(np.float32) / 255.0 > t).astype(np.uint8)
            a, b = iou_dice(pred, gts[i])
            ious_t.append(a)
            dices_t.append(b)
            ars_t.append(area_ratio(pred, gts[i]))
            hd, _ = hd95_assd(pred, gts[i])
            hds_t.append(hd)
        sweep.append(dict(thr=t, iou=float(np.mean(ious_t)), dice=float(np.mean(dices_t)),
                          hd95=float(np.nanmean(hds_t)), area_ratio=float(np.nanmean(ars_t))))

    with open(OUTPUT_DIR / "threshold_sweep.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=["thr", "iou", "dice", "hd95", "area_ratio"])
        w.writeheader()
        for r in sweep:
            w.writerow({k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()})
    plot_sweep(sweep, PREVIEW_DIR / "threshold_sweep.png")

    print("\n阈值扫描：")
    print("  thr    IoU    Dice   HD95  面积比")
    for r in sweep:
        print(f"  {r['thr']:.2f}  {r['iou']:.4f}  {r['dice']:.4f}  {r['hd95']:5.2f}  {r['area_ratio']:.3f}")

    # 失败子集 & 低对比度子集上，换阈值到底有没有用
    def subset_mean(sel, t):
        vals = []
        for r in sel:
            i = idx[r["stem"]]
            pred = (probs[i].astype(np.float32) / 255.0 > t).astype(np.uint8)
            vals.append(iou_dice(pred, gts[i])[0])
        return float(np.mean(vals)) if vals else float("nan")

    low_contrast = sorted(records, key=lambda r: (r["contrast"] if r["contrast"] == r["contrast"] else 1e9))[: int(len(records) * 0.25)]
    sub = {
        "fail_subset(n=%d)" % len(fails): {"iou@0.50": subset_mean(fails, MAIN_THR),
                                           "iou@0.35": subset_mean(fails, ALT_THR)},
        "low_contrast(n=%d)" % len(low_contrast): {"iou@0.50": subset_mean(low_contrast, MAIN_THR),
                                                   "iou@0.35": subset_mean(low_contrast, ALT_THR)},
        "all(n=%d)" % len(records): {"iou@0.50": subset_mean(records, MAIN_THR),
                                     "iou@0.35": subset_mean(records, ALT_THR)},
    }
    print("\n换阈值 0.50 → 0.35 的分组效果：")
    for k, v in sub.items():
        print(f"  {k:22s} IoU {v['iou@0.50']:.4f} → {v['iou@0.35']:.4f}  "
              f"({(v['iou@0.35'] - v['iou@0.50']):+.4f})")

    # ---- 汇总 ----
    summary = {
        "val_n": len(records),
        "main_thr": MAIN_THR, "alt_thr": ALT_THR,
        "overall": {
            "iou": round(float(ious.mean()), 4),
            "dice": round(float(np.mean([r["dice"] for r in records])), 4),
            "hd95": round(float(np.nanmean([r["hd95"] for r in records])), 2),
            "area_ratio": round(float(np.nanmean([r["area_ratio"] for r in records])), 4),
        },
        "fail_iou_threshold": args.fail_iou,
        "fail_n": len(fails),
        "fail_rate": round(len(fails) / len(records), 4),
        "fail_mean_iou": round(float(np.mean([r["iou"] for r in fails])), 4) if fails else None,
        "bands": {
            band: {"n": sum(n.values()),
                   "counts": n,
                   "pct": {k: round(v / max(sum(n.values()), 1) * 100, 1) for k, v in n.items()}}
            for band, n in band_counts.items()
        },
        "threshold_sweep": [{k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()}
                            for r in sweep],
        "threshold_effect": {k: {kk: round(vv, 4) for kk, vv in v.items()} for k, v in sub.items()},
        "rules": RULE,
        "note": "auto_tag 为图像处理代理量自动判定，failure_cases.csv 中 manual_tag 可人工复核",
    }
    with open(OUTPUT_DIR / "error_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"\n汇总 -> {OUTPUT_DIR / 'error_summary.json'}")


if __name__ == "__main__":
    main()
