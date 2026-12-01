"""
第 17 步：质量门控的跨库效果对比（PH2，训练时完全没见过）

为什么单独做这一步
------------------
16 步的门控阈值（对比度 15.6 / 22.4）全部在 ISIC val 519 张上标定，
PH2 上从未验证过。阈值型方法最典型的失败方式就是"换库即失效"，
所以必须拿 PH2 做一次对照，而不是只在 ISIC 上说有效。

本脚本做两件事
--------------
A. 直接套 ISIC 阈值：检验阈值能否跨库平移。
   PH2 是放大裁切图（病灶占比大、边界清晰），对比度整体偏高，
   预期大量样本落进"可信"档 —— 若如此，说明阈值不可平移。
B. 用 PH2 自身分位数分档：检验门控的**机制**（低对比度→低 IoU）
   在不同数据集上是否仍然成立。机制成立而阈值不成立，结论就是
   "门控有效，但阈值需要在目标域上重新标定"。

推理口径与 05_demo_cli / 09_boundary_fix 完全一致：集成×2 + TTA5。

输出
----
outputs/ph2_gate.csv          逐张：IoU、A/B/C/对比度、ISIC 档位
outputs/previews/ph2_gate.png 双面板图（阈值平移失败 / 分位数机制成立）
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from scipy import stats

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from configs.config import CHECKPOINT_DIR, IMG_SIZE, OUTPUT_DIR, PREVIEW_DIR  # noqa: E402
from src.pipeline_utils import read_image, resize_pair, read_mask  # noqa: E402
from src.quality_gate import CONTRAST_OK, CONTRAST_WARN, features, REF_IOU  # noqa: E402

import torch  # noqa: E402
import segmentation_models_pytorch as smp  # noqa: E402

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
PH2_IMG_DIR = PROJECT_ROOT / "PH2Dataset" / "PH2 Dataset images"
BAD_IOU = 0.5


# ---------------------------------------------------------------- 模型
def load_member(ckpt: Path):
    ck = torch.load(ckpt, map_location=DEVICE, weights_only=False)
    m = smp.Unet(encoder_name=ck.get("encoder", "resnet34"),
                 encoder_weights=None, in_channels=3, classes=1).to(DEVICE)
    m.load_state_dict(ck["model"])
    m.eval()
    print(f"  成员 {ckpt.name}  ep={ck.get('epoch')}")
    return m


def _modes():
    return [
        (lambda t: t, lambda p: p),
        (lambda t: torch.flip(t, [3]), lambda p: torch.flip(p, [2])),
        (lambda t: torch.flip(t, [2]), lambda p: torch.flip(p, [1])),
        (lambda t: torch.rot90(t, 1, [2, 3]), lambda p: torch.rot90(p, -1, [1, 2])),
        (lambda t: torch.rot90(t, -1, [2, 3]), lambda p: torch.rot90(p, 1, [1, 2])),
    ]


def prob_ensemble(models, x):
    """(1,3,H,W) → 平均概率 (H,W)。两模型等权，TTA 五折求和后**必须除以总折数**。"""
    total = torch.zeros(x.shape[0], x.shape[2], x.shape[3], device=x.device)
    modes = _modes()
    with torch.no_grad():
        for m in models:
            for fwd, inv in modes:
                total += inv(torch.sigmoid(m(fwd(x)))[:, 0])
    return (total / (len(models) * len(modes)))[0].cpu().numpy()


# ---------------------------------------------------------------- 数据
def list_pairs() -> list[tuple[str, Path, Path]]:
    out = []
    for d in sorted(p for p in PH2_IMG_DIR.iterdir() if p.is_dir()):
        n = d.name
        img = d / f"{n}_Dermoscopic_Image" / f"{n}.bmp"
        msk = d / f"{n}_lesion" / f"{n}_lesion.bmp"
        if img.exists() and msk.exists():
            out.append((n, img, msk))
    return out


def iou_of(pred, gt) -> float:
    inter = int(np.logical_and(pred > 0, gt > 0).sum())
    union = int(np.logical_or(pred > 0, gt > 0).sum())
    return inter / union if union else float("nan")


# ---------------------------------------------------------------- 作图
def make_figure(df: pd.DataFrame, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.4))

    # 左：对比度分布（ISIC vs PH2），标出 ISIC 阈值
    ax = axes[0]
    ax.hist(df["contrast"].dropna(), bins=30, color="#1E4FA8", alpha=0.8)
    for t, lab in [(CONTRAST_WARN, f"ISIC q40 = {CONTRAST_WARN:.0f}"),
                   (CONTRAST_OK, f"ISIC q60 = {CONTRAST_OK:.0f}")]:
        ax.axvline(t, color="#D9534F", ls="--", lw=1.6, label=lab)
    ax.set_xlabel("PH2 上的对比度（Lab-L 亮度差）", fontsize=11)
    ax.set_ylabel("样本数", fontsize=11)
    n_low = int((df["contrast"] < CONTRAST_WARN).sum())
    ax.set_title(f"PH2 对比度整体偏高：仅 {n_low}/{len(df)} 张落入警告档", fontsize=13, pad=9)
    ax.legend(fontsize=9.5, loc="upper right")
    ax.grid(alpha=0.22, ls="--")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)

    # 右：PH2 自身五分位
    ax = axes[1]
    d = df.dropna(subset=["contrast", "iou"]).copy()
    d["q"] = pd.qcut(d["contrast"], 5, labels=False, duplicates="drop")
    g = d.groupby("q")["iou"].agg(["mean", "size"])
    bars = ax.bar([f"Q{i + 1}" for i in g.index], g["mean"], color="#1E4FA8", width=0.62, alpha=0.88)
    bars[0].set_color("#D9534F")
    for b, v in zip(bars, g["mean"]):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.012, f"{v:.3f}", ha="center", fontsize=10.5)
    rho = stats.spearmanr(d["contrast"], d["iou"]).statistic
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("PH2 内部对比度五分位", fontsize=11)
    ax.set_ylabel("组内平均 IoU", fontsize=11)
    ax.set_title(f"机制仍成立：Q1 {g['mean'].iloc[0]:.3f} → Q5 {g['mean'].iloc[-1]:.3f}（ρ={rho:+.2f}）",
                 fontsize=13, pad=9)
    ax.grid(axis="y", alpha=0.22, ls="--")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)

    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"图：{path}")


# ---------------------------------------------------------------- 主流程
def main() -> None:
    models = [load_member(CHECKPOINT_DIR / n) for n in ("unet_best.pth", "unet_bnd.pth")]
    pairs = list_pairs()
    print(f"PH2 样本：{len(pairs)} 张\n")

    rows = []
    for i, (name, ip, mp) in enumerate(pairs, 1):
        img = read_image(ip)
        gt_src = read_mask(mp)
        img_r, gt = resize_pair(img, gt_src, IMG_SIZE)
        x = torch.from_numpy(img_r.transpose(2, 0, 1).astype(np.float32) / 255.0)[None].to(DEVICE)
        prob = prob_ensemble(models, x)
        pred = (prob > 0.5).astype(np.uint8)

        f = features(img_r, pred)
        iou = iou_of(pred, gt)
        rows.append(dict(name=name, iou=iou, **f))
        if i % 50 == 0:
            print(f"  {i}/{len(pairs)}", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(OUTPUT_DIR / "ph2_gate.csv", index=False, encoding="utf-8-sig")

    # ---- A. 直接套 ISIC 阈值 ----
    def isic_level(c):
        if not np.isfinite(c):
            return "无法判定"
        return "警告" if c < CONTRAST_WARN else ("注意" if c < CONTRAST_OK else "可信")

    df["level_isic"] = df["contrast"].map(isic_level)
    print(f"\n=== A. 直接套 ISIC 阈值（{CONTRAST_WARN:.1f} / {CONTRAST_OK:.1f}）===")
    print(f"{'档':<6}{'n':>4}{'占比':>7}{'实际IoU均值':>12}{'ISIC该档均值':>14}")
    for lv in ("警告", "注意", "可信", "无法判定"):
        s = df[df["level_isic"] == lv]
        if s.empty:
            continue
        ref = REF_IOU.get(lv, (np.nan,) * 3)[2]
        print(f"{lv:<6}{len(s):>4}{len(s) / len(df) * 100:>6.0f}%{s['iou'].mean():>12.4f}{ref:>14.3f}")

    # ---- B. PH2 自身分位数 ----
    d = df.dropna(subset=["contrast", "iou"]).copy()
    d["q"] = pd.qcut(d["contrast"], 5, labels=False, duplicates="drop")
    print("\n=== B. PH2 自身五分位（检验机制，而非阈值）===")
    g = d.groupby("q")["iou"].agg(["size", "mean", "median"])
    for k, r in g.iterrows():
        print(f"  Q{int(k) + 1}  n={int(r['size']):3d}  IoU均值={r['mean']:.4f}  中位={r['median']:.4f}")

    rho_all = stats.spearmanr(d["contrast"], d["iou"])
    top2 = d[d["q"].isin([0, 1])]["iou"]
    bot3 = d[d["q"].isin([2, 3, 4])]["iou"]
    print(f"\n  PH2 内 Spearman ρ = {rho_all.statistic:+.3f} (p={rho_all.pvalue:.1e})")
    print(f"  低分组(Q1+Q2) IoU {top2.mean():.4f}  vs  高分组(Q3-Q5) {bot3.mean():.4f}"
          f"  差 {top2.mean() - bot3.mean():+.4f}")

    # 严重失败在 PH2 里有多少
    n_bad = int((d["iou"] < BAD_IOU).sum())
    print(f"  PH2 严重失败(IoU<{BAD_IOU})：{n_bad}/{len(d)} 张"
          f"（低分组占 {int((d[d['q'].isin([0, 1])]['iou'] < BAD_IOU).sum())} 张）")

    make_figure(df, PREVIEW_DIR / "ph2_gate.png")

    print("\n结论：")
    print("  A 说明阈值能否跨库——若几乎全部落进可信档，则阈值不可平移；")
    print("  B 说明机制能否跨库——若 Q1→Q5 仍单调，则门控有效但需在目标域重标定。")


if __name__ == "__main__":
    main()
