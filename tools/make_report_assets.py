"""生成汇报用图表素材：训练曲线 + 指标对比 + 混淆示意。"""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

ROOT = Path(r"E:\Desktop\skin_lesion_seg")
ASSETS = ROOT / "progress_report" / "assets"
ASSETS.mkdir(parents=True, exist_ok=True)

BLUE, DEEP, MID, RED, GREY = "#1E4FA8", "#0E3F8C", "#3D7BD9", "#D9534F", "#8B97A8"

rows = list(csv.DictReader(open(ROOT / "outputs" / "train_log.csv", encoding="utf-8")))
ep = np.array([int(r["epoch"]) for r in rows])
tr_iou = np.array([float(r["train_iou"]) for r in rows])
va_iou = np.array([float(r["val_iou"]) for r in rows])
tr_loss = np.array([float(r["train_loss"]) for r in rows])
va_loss = np.array([float(r["val_loss"]) for r in rows])

# ---------- 1. 训练曲线（双轴） ----------
fig, ax1 = plt.subplots(figsize=(9, 5.0), dpi=200)
ax1.plot(ep, tr_loss, color=GREY, lw=2, ls="--", label="训练损失")
ax1.plot(ep, va_loss, color=RED, lw=2.4, label="验证损失")
ax1.set_xlabel("Epoch", fontsize=12)
ax1.set_ylabel("BCE + Dice 损失", fontsize=12, color=RED)
ax1.tick_params(axis="y", labelcolor=RED)
ax1.set_xticks(ep)

ax2 = ax1.twinx()
ax2.plot(ep, tr_iou, color=MID, lw=2.4, label="训练 IoU")
ax2.plot(ep, va_iou, color=BLUE, lw=2.8, label="验证 IoU")
ax2.set_ylabel("IoU", fontsize=12, color=BLUE)
ax2.tick_params(axis="y", labelcolor=BLUE)
ax2.set_ylim(0.55, 0.90)
ax2.axvline(14, color=BLUE, lw=1, ls=":", alpha=0.6)
ax2.annotate("best epoch=14\nval IoU 0.8315", xy=(14, 0.8315), xytext=(9.2, 0.615),
             fontsize=10, color=DEEP,
             arrowprops=dict(arrowstyle="->", color=BLUE, lw=1.2))

lines = [l for l in ax1.get_lines() + ax2.get_lines() if not l.get_label().startswith("_")]
ax1.legend(lines, [l.get_label() for l in lines], loc="lower right", fontsize=10, frameon=False)
ax1.set_title("U-Net(ResNet34) 微调收敛过程 · 15 epoch", fontsize=14, color=DEEP, pad=12)
ax1.grid(alpha=0.25, ls=":")
for s in ["top"]:
    ax1.spines[s].set_visible(False)
fig.tight_layout()
fig.savefig(ASSETS / "train_curve.png", bbox_inches="tight", facecolor="white")
plt.close(fig)

# ---------- 2. 指标对比（分组柱状） ----------
labels = ["IoU", "Dice"]
otsu = [0.4649, 0.5487]
unet = [0.8315, 0.9002]
x = np.arange(len(labels))
w = 0.30

fig, ax = plt.subplots(figsize=(7.2, 4.6), dpi=200)
b1 = ax.bar(x - w / 2, otsu, w, color=GREY, label="Otsu 基线")
b2 = ax.bar(x + w / 2, unet, w, color=BLUE, label="U-Net 微调")
for bars in (b1, b2):
    for b in bars:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.018,
                f"{b.get_height():.3f}", ha="center", fontsize=13, color=DEEP)
ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=14)
ax.set_ylim(0, 1.05)
ax.set_ylabel("分数", fontsize=12)
ax.legend(frameon=False, fontsize=11, loc="upper left")
ax.grid(axis="y", alpha=0.25, ls=":")
for s in ["top", "right"]:
    ax.spines[s].set_visible(False)
ax.annotate("+0.367", xy=(w / 2 + 0.02, 0.83), xytext=(0.42, 0.93), fontsize=12, color=RED,
            arrowprops=dict(arrowstyle="->", color=RED, lw=1.2))
ax.set_title("验证集 (519 张) 定量对比", fontsize=14, color=DEEP, pad=10)
fig.tight_layout()
fig.savefig(ASSETS / "metrics_compare.png", bbox_inches="tight", facecolor="white")
plt.close(fig)

# ---------- 3. IoU 分布直方图 ----------
import csv as _csv
mrows = list(_csv.DictReader(open(ROOT / "outputs" / "otsu_metrics_val.csv", encoding="utf-8")))
vals = np.array([float(r["iou"]) for r in mrows])
fig, ax = plt.subplots(figsize=(8.2, 4.4), dpi=200)
ax.hist(vals, bins=40, color=MID, edgecolor="white", linewidth=0.6)
ax.axvline(vals.mean(), color=RED, lw=2, ls="--")
ax.text(vals.mean() + 0.02, ax.get_ylim()[1] * 0.88, f"均值 {vals.mean():.3f}", color=RED, fontsize=12)
ax.set_xlabel("单张 IoU", fontsize=12)
ax.set_ylabel("图像数量", fontsize=12)
ax.set_title("Otsu 基线失败模式：28.7% 样本 IoU 接近 0", fontsize=14, color=DEEP, pad=10)
ax.grid(alpha=0.2, ls=":")
for s in ["top", "right"]:
    ax.spines[s].set_visible(False)
fig.tight_layout()
fig.savefig(ASSETS / "otsu_iou_hist.png", bbox_inches="tight", facecolor="white")
plt.close(fig)

low = (vals < 0.1).sum()
print("生成完成:", [p.name for p in ASSETS.glob("*.png")])
print(f"Otsu IoU<0.1 的样本数 = {low} / {len(vals)} = {low/len(vals)*100:.1f}%")
print(f"Otsu IoU 中位数 = {np.median(vals):.4f}")
