"""
第 9 步：边界误差的修复验证 —— 降阈值不管用，换四条路

背景
----
06 步的阈值实验已证明：决策阈值从 0.25 扫到 0.60，IoU 只波动 ±0.003，
且面积比随阈值下降单调上升（1.023 → 1.064）。说明误差不是"置信度整体偏移"，
而是**边界形状画错了**——网络把毛刺状的病灶输出成平滑凸包，凹陷被填平。
调阈值只是整体膨胀/收缩，对"形状错"天然无效。

本脚本不动训练，先验证四种推理端方案，看哪条真的把凹陷补回来：

  M0  256 / thr .50        训练分辨率推理（基线，直接读 06 的概率缓存）
  M1  512 / thr .50        高分辨率推理：decoder 的 skip 连接能拿到更细的边界纹理
  M2  512 + hflip TTA      水平翻转平均，压掉单次推理的边界抖动
  M3  M2 + GrabCut         用原图颜色梯度把轮廓吸附到真实边缘（后处理细化）

诊断指标（关键是前两个，直接量化"包成一整个凸团"）
--------------------------------------------------
  hull_gap_fp   凸包残差假阳性率
                = 预测落在 conv(GT)−GT（GT 的凹陷区）内的像素 / 该区域像素
                基线高 → 确实在填凹陷；修复方案应把它压下来
  bf1@2px       边界 F1（容差 2 像素），只看轮廓是否贴着真实边缘
  iou / dice / hd95 / area_ratio   常规指标，保持与 06 步口径一致

用法
----
    python src/09_boundary_fix.py                # 跑 M0~M3 全部
    python src/09_boundary_fix.py --only M0,M2   # 只跑指定方案
    python src/09_boundary_fix.py --limit 80     # 先小样本试水速查

产出（outputs/）
    boundary_fix_metrics.csv    逐样本 × 各方案的指标
    boundary_fix_summary.json   各方案汇总
    previews/boundary_fix_cmp.png     指标对比柱状图
    previews/boundary_fix_cases.png   凹陷最严重的 6 例逐方案对照
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from configs.config import (  # noqa: E402
    CHECKPOINT_DIR, OUTPUT_DIR, PROCESSED_DIR, RAW_DIRS, SPLIT_DIR,
)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
PREVIEW_DIR = OUTPUT_DIR / "previews"

# 512 推理的统一输入边长；评估统一回到 256（与 06 步同口径，特征量化也在 256 上做）
BIG = 512
SMALL = 256
MAIN_THR = 0.50


# ============================================================
# 复用 06 步的模型加载与指标（文件名带数字开头，用 importlib 载入）
# ============================================================
def _load_mod06():
    p = Path(__file__).with_name("06_error_analysis.py")
    spec = importlib.util.spec_from_file_location("ea06", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


EA = _load_mod06()


# ============================================================
# 数据：直接读原始分辨率图，按 splits/val.txt 对齐
# ============================================================
class RawValDS(Dataset):
    """返回 (512 float CHW, 256 BGR uint8, 256 GT uint8, stem)。

    - 512 图：给高分辨率推理用，INTER_LINEAR 拉伸（与训练 resize 方式一致）
    - 256 BGR：给 GrabCut 用，要保留原始颜色梯度
    - 256 GT：读预处理产物，保证与 06 步基线逐像素可比
    """

    def __init__(self, stems, big: int = BIG, small: int = SMALL):
        self.stems = stems
        self.big, self.small = big, small
        # val 里 519 张是从 Training 集切出来的，另 100 张 test 才是官方 Validation，
        # 所以原图要在两个目录里都找
        self.img_dirs = [RAW_DIRS["train_img"], RAW_DIRS["val_img"]]
        self.gt_dir = PROCESSED_DIR / "val" / "masks"

    def _raw_path(self, stem: str) -> Path:
        for d in self.img_dirs:
            p = d / f"{stem}.jpg"
            if p.exists():
                return p
        raise FileNotFoundError(f"{stem}.jpg 在原始 Training/Validation 目录都没找到")

    def __len__(self):
        return len(self.stems)

    def __getitem__(self, i):
        stem = self.stems[i]
        bgr = cv2.imread(str(self._raw_path(stem)), cv2.IMREAD_COLOR)
        if bgr is None:
            raise FileNotFoundError(self._raw_path(stem))
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

        big = cv2.resize(rgb, (self.big, self.big), interpolation=cv2.INTER_LINEAR)
        small_bgr = cv2.resize(bgr, (self.small, self.small), interpolation=cv2.INTER_LINEAR)

        gt = cv2.imread(str(self.gt_dir / f"{stem}.png"), cv2.IMREAD_GRAYSCALE)
        gt = (gt > 127).astype(np.uint8)

        x = torch.from_numpy(big.transpose(2, 0, 1).copy()).float() / 255.0
        return x, small_bgr, gt, stem


def load_stems(limit: int | None = None):
    stems = [ln.strip() for ln in open(SPLIT_DIR / "val.txt", encoding="utf-8") if ln.strip()]
    if limit:
        stems = stems[:limit]
    return stems


# ============================================================
# 指标：在 06 的基础上补两个"专抓形状错"的量
# ============================================================
def mask_boundary(m01, k: int = 3):
    return EA._boundary(m01, k)


def boundary_f1(pred01, gt01, tol: float = 2.0):
    """边界 F1：预测边界点有多少落在 GT 边界 tol 像素内，反之亦然。"""
    pb, gb = mask_boundary(pred01), mask_boundary(gt01)
    if pb.sum() == 0 or gb.sum() == 0:
        return 0.0
    dt_g = cv2.distanceTransform(1 - gb, cv2.DIST_L2, 5)
    dt_p = cv2.distanceTransform(1 - pb, cv2.DIST_L2, 5)
    prec = float((dt_g[pb > 0] <= tol).mean())
    rec = float((dt_p[gb > 0] <= tol).mean())
    return 0.0 if prec + rec == 0 else 2 * prec * rec / (prec + rec)


def hull_gap_fp(pred01, gt01):
    """凸包残差假阳性率：GT 凹陷区里，预测占了多少。

    做法：对 GT 求凸包 → gap = 凸包 − GT（就是 GT 的所有凹陷）→
          看预测在 gap 内覆盖的比例。基线把病灶当凸团处理，这个值会很高。
    gap 面积小于图像 0.5% 时该样本无意义，返回 NaN。
    """
    g = (gt01 > 0).astype(np.uint8)
    cnts, _ = cv2.findContours(g, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return float("nan")
    hull = np.zeros_like(g)
    cv2.drawContours(hull, [cv2.convexHull(np.vstack(cnts))], -1, 1, -1)
    gap = (hull > 0) & (g == 0)
    if gap.sum() < 0.005 * g.size:
        return float("nan")
    return float(((pred01 > 0) & gap).sum() / gap.sum())


def iou_dice(pred01, gt01):
    p, g = pred01 > 0, gt01 > 0
    inter = float((p & g).sum())
    union = float((p | g).sum())
    s = float(p.sum() + g.sum())
    return (inter / union if union else 0.0), (2 * inter / s if s else 0.0)


def all_metrics(pred01, gt01) -> dict:
    iou, dice = iou_dice(pred01, gt01)
    hd, _ = EA.hd95_assd(pred01, gt01)
    return dict(iou=float(iou), dice=float(dice), hd95=float(hd),
                area_ratio=EA.area_ratio(pred01, gt01),
                bf1=boundary_f1(pred01, gt01),
                hull_gap_fp=hull_gap_fp(pred01, gt01))


# ============================================================
# 掩膜清理与 GrabCut 细化
# ============================================================
def clean_mask(m01, min_area: int = 60):
    """去碎块 + 填小洞，避免后处理引入孤立噪点把指标带偏。"""
    m = (m01 > 0).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, 8)
    if n <= 1:
        return m
    keep = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    out = (lab == keep).astype(np.uint8)
    # 填洞：从边框泛洪背景，未泛洪到的封闭区域即为洞
    ff = out.copy()
    h, w = out.shape
    mask2 = np.zeros((h + 2, w + 2), np.uint8)
    cv2.floodFill(ff, mask2, (0, 0), 1)
    holes = (ff == 0).astype(np.uint8)
    return ((out | holes) > 0).astype(np.uint8)


def grabcut_refine(img_bgr, prob, thr: float = MAIN_THR, iters: int = 3):
    """以概率图为 trimap 初始化，在原图颜色梯度上迭代，让轮廓吸附到真实边缘。

    > 0.80 确定为前景，< 0.05 确定为背景，中间是"可能前景"——
    正是凹陷处该有的状态：网络不确定，交给图像证据决定。
    """
    trimap = np.full(img_bgr.shape[:2], cv2.GC_PR_BGD, np.uint8)
    trimap[prob > 0.80] = cv2.GC_FGD
    trimap[prob < 0.05] = cv2.GC_BGD
    bgd, fgd = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
    try:
        cv2.grabCut(img_bgr, trimap, None, bgd, fgd, iters, cv2.GC_INIT_WITH_MASK)
    except cv2.error:
        return clean_mask(prob > thr)
    out = ((trimap == cv2.GC_FGD) | (trimap == cv2.GC_PR_FGD)).astype(np.uint8)
    return clean_mask(out)


# ============================================================
# 推理：256 走缓存，512 现场算（含 hflip TTA）
# ============================================================
def load_gt(stems):
    """GT 统一取预处理产物（256 二值），保证与 06 步基线逐像素可比。"""
    out = []
    for s in stems:
        m = cv2.imread(str(PROCESSED_DIR / "val" / "masks" / f"{s}.png"), cv2.IMREAD_GRAYSCALE)
        out.append((m > 127).astype(np.uint8))
    return np.stack(out)


@torch.no_grad()
def infer_big(model, ds, batch_size: int, need_plain: bool, need_tta: bool, tag: str):
    """512 推理，一次前向同时产出「单次」和「hflip 平均」两份概率，避免重复计算。"""
    dl = DataLoader(ds, batch_size=batch_size, shuffle=False,
                    num_workers=2, pin_memory=torch.cuda.is_available())
    plain_list, tta_list, stems, smalls = [], [], [], []
    for bi, (x, small_bgr, _, stem) in enumerate(dl):
        x = x.to(DEVICE, non_blocking=True)
        p = torch.sigmoid(model(x))
        p_flip = None
        if need_tta:
            p_flip = (p + torch.sigmoid(model(torch.flip(x, dims=[3]))).flip(dims=[3])) / 2

        def to_small(logit_t):
            # 概率图下采样回 256：线性插值保留亚像素边界信息，再切阈值
            arr = logit_t[:, 0].float().cpu().numpy()
            return [cv2.resize(arr[k], (SMALL, SMALL), interpolation=cv2.INTER_LINEAR)
                    for k in range(arr.shape[0])]

        if need_plain:
            plain_list.extend(to_small(p))
        if need_tta:
            tta_list.extend(to_small(p_flip))
        smalls.extend(batch_bgr for batch_bgr in small_bgr.numpy().astype(np.uint8))
        stems.extend(list(stem))
        if (bi + 1) % 20 == 0:
            print(f"    {tag}: {min((bi+1)*batch_size, len(ds))}/{len(ds)}", flush=True)

    to_stack = lambda L: np.stack(L) if L else None  # noqa: E731
    return to_stack(plain_list), to_stack(tta_list), smalls, stems


def infer_small_cached(stems):
    """读 06 步落盘的概率缓存（0-255 uint8），并对齐到当前样本顺序。"""
    cache = OUTPUT_DIR / "unet_probs_val.npy"
    order_file = OUTPUT_DIR / "val_stems.txt"
    if not cache.exists() or not order_file.exists():
        raise FileNotFoundError(
            f"缺少概率缓存 {cache}，先跑一次 `python src/06_error_analysis.py` 生成")
    probs = np.load(cache).astype(np.float32) / 255.0
    cached_stems = [ln.strip() for ln in open(order_file, encoding="utf-8") if ln.strip()]
    idx = {s: i for i, s in enumerate(cached_stems)}
    picked = [idx[s] for s in stems]
    return probs[picked]


@torch.no_grad()
def infer_small_live(model, ds, batch_size: int, thr: float):
    """256 现场推理（换了权重、缓存对不上时用）。直接用 256 BGR 图转 RGB 前向。"""
    dl = DataLoader(ds, batch_size=batch_size, shuffle=False,
                    num_workers=2, pin_memory=torch.cuda.is_available())
    out = []
    for x, small_bgr, _, _ in dl:
        rgb = small_bgr[:, :, :, [2, 1, 0]].float().div(255.0).permute(0, 3, 1, 2)
        p = torch.sigmoid(model(rgb.to(DEVICE)))[:, 0].float().cpu().numpy()
        out.extend((p[k] > thr).astype(np.uint8) for k in range(p.shape[0]))
    return out


# ============================================================
# 图表
# ============================================================
def plot_compare(summary: dict, out_path: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
    plt.rcParams["axes.unicode_minus"] = False

    DEEP, BLUE, MID, RED, GREY = "#0E3F8C", "#1E4FA8", "#3D7BD9", "#D9534F", "#8B97A8"
    names = list(summary.keys())
    labels = [summary[n]["label"] for n in names]

    panels = [
        ("iou", "IoU ↑", "%.4f", DEEP),
        ("hd95_median", "HD95 中位数 ↓", "%.2f", RED),
        ("area_ratio", "面积比 ↓", "%.3f", MID),
        ("hull_gap_fp", "凹陷区误填率 ↓", "%.3f", "#7A4FA8"),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(15.5, 4.2), dpi=200)
    for ax, (key, title, fmt, color) in zip(axes, panels):
        vals = [summary[n][key] for n in names]
        bars = ax.bar(range(len(names)), vals, color=color, alpha=0.88, width=0.62)
        base = vals[0]
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v, fmt % v, ha="center",
                    va="bottom", fontsize=8.5, color="#333")
        # 基线参考线：一眼看出有没有改善
        ax.axhline(base, color=GREY, ls="--", lw=1.2, zorder=0)
        ax.set_xticks(range(len(names)))
        ax.set_xticklabels(labels, fontsize=9, rotation=18, ha="right")
        ax.set_title(title, fontsize=12, color=DEEP)
        ax.grid(axis="y", alpha=0.2, ls=":")
        ax.spines[["top", "right"]].set_visible(False)

    fig.suptitle("边界修复方案对比（val 519 例，虚线为基线 M0）",
                 fontsize=13.5, color=DEEP, y=1.02)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"方案对比图 -> {out_path}")


def _strip(text, w, fs=0.42):
    bar = np.full((22, w, 3), 30, np.uint8)
    cv2.putText(bar, text, (4, 16), cv2.FONT_HERSHEY_SIMPLEX, fs,
                (255, 255, 255), 1, cv2.LINE_AA)
    return bar


def plot_cases(cases, out_path: Path):
    """cases: [(stem, img256, gt, {name: pred})]，每行一例、每列一个方案。"""
    names = list(cases[0][3].keys())
    rows = []
    for stem, img, gt, preds in cases:
        cnts, _ = cv2.findContours(gt, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        tiles = []
        # 首列：原图 + GT 绿轮廓，作为形状参照
        base = img.copy()
        cv2.drawContours(base, cnts, -1, (60, 220, 90), 2)
        tiles.append(np.vstack([_strip(f"{stem}  GT=绿线", SMALL), base]))
        for nm in names:
            p = preds[nm]
            vis = img.copy()
            red = np.zeros_like(vis)
            red[p > 0] = (60, 60, 255)
            vis = cv2.addWeighted(vis, 0.68, red, 0.42, 0)
            cv2.drawContours(vis, cnts, -1, (60, 220, 90), 1)       # GT 细绿线
            c2, _ = cv2.findContours(p, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(vis, c2, -1, (40, 40, 235), 2)         # 预测红线
            gap = hull_gap_fp(p, gt)
            lbl = f"{nm} 凹陷误填={gap:.2f}" if gap == gap else nm
            tiles.append(np.vstack([_strip(lbl, SMALL), vis]))
        parts = []
        for i, t in enumerate(tiles):
            if i:
                parts.append(np.full((t.shape[0], 6, 3), 255, np.uint8))
            parts.append(t)
        rows.append(np.hstack(parts))

    sep = np.full((6, rows[0].shape[1], 3), 255, np.uint8)
    stack = []
    for i, r in enumerate(rows):
        if i:
            stack.append(sep)
        stack.append(r)
    grid = np.vstack(stack)
    cv2.imencode(".png", grid)[1].tofile(str(out_path))
    print(f"案例对照 -> {out_path}")


# ============================================================
# 主流程
# ============================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="M0,M1,M2,M3", help="要跑哪些方案，逗号分隔")
    ap.add_argument("--limit", type=int, default=0, help="只跑前 N 例（调试用）")
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--thr", type=float, default=MAIN_THR)
    ap.add_argument("--ckpt", default="", help="指定权重（默认 unet_best.pth）；换权重时 M0 改为现场推理")
    ap.add_argument("--tag", default="", help="输出文件名后缀，便于多权重并存对比")
    ap.add_argument("--compare-ckpt", default="",
                    help="新权重路径：同一次运行里同时评估旧权重(BCE+Dice)与新权重，直接出对比表")
    args = ap.parse_args()

    want = [s.strip() for s in args.only.split(",") if s.strip()]
    stems = load_stems(args.limit or None)
    print(f"样本 {len(stems)} 例 | 设备 {DEVICE} | 阈值 {args.thr}")

    ds = RawValDS(stems)
    gt_ref = load_gt(stems)
    preds = {}          # name -> list of 256 掩膜
    labels = {"OLD": "旧权重 BCE+Dice", "NEW": "边界损失微调",
              "M0": "M0 256", "M1": "M1 512", "M2": "M2 512+TTA", "M3": "M3 +GrabCut"}

    model = None
    if any(m in want for m in ("M1", "M2", "M3")):
        ckpt = Path(args.ckpt) if args.ckpt else CHECKPOINT_DIR / "unet_best.pth"
        model = EA.load_model(ckpt)

    # ---- M0：训练分辨率 ----
    if "M0" in want:
        if args.ckpt:
            # 换了权重，旧缓存作废：现场 256 推理
            print("[M0] 256 现场推理（指定了 --ckpt，不使用缓存）")
            ckpt = Path(args.ckpt)
            m0 = model if model is not None else EA.load_model(ckpt)
            preds["M0"] = infer_small_live(m0, ds, args.batch_size, args.thr)
            if model is None:
                model = m0
        else:
            print("[M0] 256 推理（读 06 步概率缓存）")
            p = infer_small_cached(stems)
            preds["M0"] = [(p[i] > args.thr).astype(np.uint8) for i in range(len(stems))]

    # ---- 新旧权重同框对比 ----
    if args.compare_ckpt:
        print("[OLD] 旧权重 256（读 06 步概率缓存）")
        p_old = infer_small_cached(stems)
        preds["OLD"] = [(p_old[i] > args.thr).astype(np.uint8) for i in range(len(stems))]
        print(f"[NEW] {Path(args.compare_ckpt).name} 256 现场推理")
        m_new = EA.load_model(Path(args.compare_ckpt))
        preds["NEW"] = infer_small_live(m_new, ds, args.batch_size, args.thr)

    # ---- M1 / M2 / M3 共用一次 512 前向 ----
    prob_plain = prob_tta = smalls = None
    need_tta = ("M2" in want) or ("M3" in want)
    if any(m in want for m in ("M1", "M2", "M3")):
        print(f"[512] 高分辨率推理{'（含 hflip TTA）' if need_tta else ''}")
        prob_plain, prob_tta, smalls, _ = infer_big(
            model, ds, args.batch_size,
            need_plain=("M1" in want), need_tta=need_tta, tag="512")
    if "M1" in want:
        preds["M1"] = [(p > args.thr).astype(np.uint8) for p in prob_plain]
    if "M2" in want:
        preds["M2"] = [(p > args.thr).astype(np.uint8) for p in prob_tta]

    # ---- M3：M2 的概率 + GrabCut 吸附到原图边缘 ----
    if "M3" in want:
        print("[M3] GrabCut 边界吸附（256 分辨率，迭代 3 次）")
        out = []
        for i in range(len(stems)):
            out.append(grabcut_refine(smalls[i], prob_tta[i], args.thr))
            if (i + 1) % 100 == 0:
                print(f"    GrabCut {i+1}/{len(stems)}", flush=True)
        preds["M3"] = out

    # ---- 逐样本评估 ----
    order_names = [n for n in ("OLD", "NEW", "M0", "M1", "M2", "M3") if n in preds]
    rows = []
    for i, stem in enumerate(stems):
        for n in order_names:
            m = all_metrics(preds[n][i], gt_ref[i])
            m.update(stem=stem, method=n)
            rows.append(m)

    csv_path = OUTPUT_DIR / f"boundary_fix_metrics{args.tag}.csv"
    fields = ["stem", "method", "iou", "dice", "hd95", "area_ratio", "bf1", "hull_gap_fp"]
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            row = {}
            for k in fields:
                v = r.get(k)
                row[k] = round(v, 4) if isinstance(v, float) and v == v else v
            w.writerow(row)
    print(f"逐样本指标 -> {csv_path}")

    # ---- 汇总 ----
    summary = {}
    for n in order_names:
        sel = [r for r in rows if r["method"] == n]
        iou = np.array([r["iou"] for r in sel], float)
        hd = np.array([r["hd95"] for r in sel], float)
        ar = np.array([r["area_ratio"] for r in sel], float)
        bf = np.array([r["bf1"] for r in sel], float)
        hg = np.array([r["hull_gap_fp"] for r in sel], float)
        summary[n] = dict(
            label=labels[n], n=len(sel),
            iou=round(float(iou.mean()), 4),
            dice=round(float(np.mean([r["dice"] for r in sel])), 4),
            hd95_mean=round(float(np.nanmean(hd)), 2),
            hd95_median=round(float(np.nanmedian(hd)), 2),
            area_ratio=round(float(np.nanmean(ar)), 4),
            bf1=round(float(np.nanmean(bf)), 4),
            hull_gap_fp=round(float(np.nanmean(hg)), 4),
            fail_rate=round(float((iou < 0.5).mean() * 100), 1),
        )

    print("\n" + "=" * 96)
    print(f"{'方案':14s} {'n':>4s} {'IoU':>7s} {'Dice':>7s} {'HD95中':>7s} "
          f"{'面积比':>7s} {'边界F1':>7s} {'凹陷误填':>8s} {'IoU<0.5':>8s}")
    for n in order_names:
        s = summary[n]
        print(f"{s['label']:14s} {s['n']:4d} {s['iou']:7.4f} {s['dice']:7.4f} "
              f"{s['hd95_median']:7.2f} {s['area_ratio']:7.3f} {s['bf1']:7.4f} "
              f"{s['hull_gap_fp']:8.4f} {s['fail_rate']:7.1f}%")
    if "M0" in summary:
        b = summary["M0"]
        print("\n相对基线 M0 的变化：")
        for n in order_names[1:]:
            s = summary[n]
            print(f"  {s['label']:14s} IoU {s['iou']-b['iou']:+.4f}  "
                  f"HD95 {s['hd95_median']-b['hd95_median']:+.2f}  "
                  f"面积比 {s['area_ratio']-b['area_ratio']:+.4f}  "
                  f"边界F1 {s['bf1']-b['bf1']:+.4f}  "
                  f"凹陷误填 {s['hull_gap_fp']-b['hull_gap_fp']:+.4f}")
    print("=" * 96)

    json_path = OUTPUT_DIR / f"boundary_fix_summary{args.tag}.json"
    json_path.write_text(json.dumps({"threshold": args.thr, "n": len(stems),
                                     "summary": summary}, ensure_ascii=False, indent=2),
                         encoding="utf-8")
    print(f"汇总 -> {json_path}")

    if len(order_names) >= 2:
        plot_compare(summary, PREVIEW_DIR / f"boundary_fix_cmp{args.tag}.png")
        # 挑凹陷误填最多的 6 例（基线视角），逐方案对照
        hg0 = {r["stem"]: r["hull_gap_fp"] for r in rows if r["method"] == order_names[0]}
        bad = sorted([s for s, v in hg0.items() if v == v], key=lambda s: -hg0[s])[:6]
        idx = {s: i for i, s in enumerate(stems)}
        cases = []
        for s in bad:
            i = idx[s]
            _, bgr, gt, _ = ds[i]
            cases.append((s, bgr.astype(np.uint8), gt,
                          {n: preds[n][i] for n in order_names}))
        plot_cases(cases, PREVIEW_DIR / f"boundary_fix_cases{args.tag}.png")


if __name__ == "__main__":
    main()
