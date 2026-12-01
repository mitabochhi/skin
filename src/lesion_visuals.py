"""
病灶指标分析图（2026-11 新增）：每张图输出一张"各指标的可视化依据"。

demo 之前的输出只有文字量化，本模块补上每项指标长什么样的图：
    面板 1  分割结果     原图 + 病灶轮廓（分析的地基）
    面板 2  A 不对称     极坐标轮廓 r(θ) 与对侧 r(θ+π) 两条曲线的偏离
    面板 3  B 形状       拟合椭圆（拉长度）+ 过渡带高亮（锐度/杂乱度的取样区）
    面板 4  C 颜色       Lab 色度平面散点：病灶内部 vs 周围皮肤
    面板 5  E 纹理       LBP 编码图：非均匀模式（粗乱纹理）标亮
    面板 6  指标汇总     ABCD + E/F 六项分级文字（只描述，不下诊断）

另提供 seg_image()：干净的分割图（原图 + 半透明掩膜 + 轮廓），
不做与 Otsu/GT 的拼对比。
"""
from __future__ import annotations

import cv2
import numpy as np

try:
    from src import lesion_analysis as la
except ImportError:
    import lesion_analysis as la

_FONT_SET = False


def _setup_font():
    global _FONT_SET
    if _FONT_SET:
        return
    import matplotlib
    for name in ("Microsoft YaHei", "SimHei", "DejaVu Sans"):
        try:
            matplotlib.rcParams["font.sans-serif"] = [name]
            break
        except Exception:
            continue
    matplotlib.rcParams["axes.unicode_minus"] = False
    _FONT_SET = True


def seg_image(img_rgb: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """干净的分割图：原图 + 半透明掩膜 + 轮廓线。"""
    m = (mask > 0).astype(np.uint8)
    ov = img_rgb.copy()
    ov[m > 0] = (0.55 * ov[m > 0] + 0.45 * np.array([0, 200, 255])).astype(np.uint8)
    cont, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(ov, cont, -1, (0, 230, 255), 2)
    return ov


def _radial_profile(m: np.ndarray, nb: int = 180):
    """轮廓极坐标半径剖面 r(θ)，与 _radial_asym 同算法，供画图。"""
    ys, xs = np.nonzero(m)
    if ys.size == 0:
        return None, None
    cy, cx = ys.mean(), xs.mean()
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cnts:
        return None, None
    pts = max(cnts, key=cv2.contourArea).reshape(-1, 2).astype(np.float32)
    dx, dy = pts[:, 0] - cx, pts[:, 1] - cy
    th, r = np.arctan2(dy, dx), np.hypot(dx, dy)
    idx = np.clip(((th + np.pi) / (2 * np.pi) * nb).astype(int), 0, nb - 1)
    prof = np.full(nb, -1.0)
    np.maximum.at(prof, idx, r)
    ok = prof > 0
    if ok.sum() < nb * 0.8:
        prof = np.interp(np.arange(nb), np.nonzero(ok)[0], prof[ok])
    elif not ok.all():
        prof[~ok] = np.median(prof[ok])
    return prof, (cx, cy)


def draw_analysis_fig(img_rgb: np.ndarray, mask: np.ndarray, res: dict, out_path: str) -> None:
    """六面板指标分析图 → out_path。res 是 la.analyze() 的返回值。"""
    _setup_font()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from skimage.feature import local_binary_pattern

    m = (mask > 0).astype(np.uint8)
    v, g = res["values"], res["grades"]

    fig = plt.figure(figsize=(15.5, 8.6), facecolor="#161A22")
    gs = fig.add_gridspec(2, 3, left=0.03, right=0.97, top=0.90, bottom=0.06,
                          wspace=0.16, hspace=0.24)
    for r_ in range(2):
        for c_ in range(3):
            ax = fig.add_subplot(gs[r_, c_])
            ax.set_facecolor("#1E242E")
            ax.tick_params(colors="#A8B2C4", labelsize=8)

    # 1 分割结果
    ax = fig.axes[0]
    ax.imshow(seg_image(img_rgb, m))
    ax.set_title("① 分割结果（病灶轮廓）", color="#F0F3F8", fontsize=11)
    ax.set_xticks([]); ax.set_yticks([])

    # 2 A 不对称：r(θ) vs r(θ+π)
    ax = fig.axes[1]
    prof, _ = _radial_profile(m)
    if prof is not None:
        half = len(prof) // 2
        th = np.linspace(0, 180, half)
        ax.plot(th, prof[:half], color="#00E5FF", lw=1.6, label="r(θ)")
        ax.plot(th, prof[half:][::-1], color="#FFD166", lw=1.6, label="对侧 r(θ+π)")
        ax.fill_between(th, prof[:half], prof[half:][::-1],
                        color="#FF7F6E", alpha=0.30)
        ax.legend(loc="upper right", fontsize=8, framealpha=0.3, labelcolor="#F0F3F8")
        ax.set_xlabel("角度（度）", color="#A8B2C4", fontsize=9)
    ax.set_title(f"② A 不对称 = {v['asym']:.3f}（{g['asym']}）红色=两半差异",
                 color="#F0F3F8", fontsize=11)

    # 3 B 形状：椭圆拟合 + 过渡带
    ax = fig.axes[2]
    k7 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    band = (cv2.dilate(m, k7) > 0) & (cv2.erode(m, k7) == 0)
    ov = img_rgb.copy()
    ov[band] = (0.35 * ov[band] + 0.65 * np.array([0, 229, 255])).astype(np.uint8)
    ax.imshow(ov)
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if cnts:
        c = max(cnts, key=cv2.contourArea)
        if len(c) >= 5:
            (cx, cy), (MA, ma), ang = cv2.fitEllipse(c)
            t = np.linspace(0, 2 * np.pi, 200)
            ex = cx + (MA / 2) * np.cos(t) * np.cos(np.deg2rad(ang)) - (ma / 2) * np.sin(t) * np.sin(np.deg2rad(ang))
            ey = cy + (MA / 2) * np.cos(t) * np.sin(np.deg2rad(ang)) + (ma / 2) * np.sin(t) * np.cos(np.deg2rad(ang))
            ax.plot(ex, ey, color="#FFD166", lw=1.5)
    ax.set_title(f"③ B 形状 {v['ellip']:.2f}（{g['ellip']}）/ 锐度 {v['bgrad']:.0f} / 过渡带 {v['bz']:.2f}（{g['bz']}）",
                 color="#F0F3F8", fontsize=10)
    ax.set_xticks([]); ax.set_yticks([])

    # 4 C 颜色：Lab a-b 散点
    ax = fig.axes[3]
    lab = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    inner = cv2.erode(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    k9 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    k15 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    ring = (cv2.dilate(m, k15) > 0) & (cv2.dilate(m, k9) == 0)
    ax.scatter(lab[..., 2][ring > 0] - 128, lab[..., 1][ring > 0] - 128,
               s=3, c="#5A6B85", label="周围皮肤", alpha=0.5)
    ax.scatter(lab[..., 2][inner > 0] - 128, lab[..., 1][inner > 0] - 128,
               s=3, c="#FF7F6E", label="病灶内部", alpha=0.55)
    ax.legend(loc="upper left", fontsize=8, framealpha=0.3, labelcolor="#F0F3F8")
    ax.set_xlabel("b*（黄-蓝）", color="#A8B2C4", fontsize=9)
    ax.set_ylabel("a*（红-绿）", color="#A8B2C4", fontsize=9)
    ax.set_title(f"④ C 色度散布比 = {v['c_hetero']:.2f}（{g['c_hetero']}）红点越散颜色越杂",
                 color="#F0F3F8", fontsize=11)

    # 5 E 纹理：LBP 编码图
    ax = fig.axes[4]
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    lbp = local_binary_pattern(gray, P=8, R=1, method="uniform")
    lbp_vis = np.where(m > 0, lbp, np.nan)
    ax.imshow(lbp_vis, cmap="magma")
    mm = cv2.moments(m, binaryImage=True)
    note = f"非均匀占比 {v['tex']:.3f}"
    ax.set_title(f"⑤ E 纹理（LBP）{note}（{g['tex']}）亮区=粗乱结构",
                 color="#F0F3F8", fontsize=11)
    ax.set_xticks([]); ax.set_yticks([])

    # 6 指标汇总（文字）：标题一行、灰色说明缩进另起一行，避免重叠
    import textwrap
    ax = fig.axes[5]
    ax.axis("off")
    items = [
        ("① 分割", "轮廓见面板 1，量纲分析全部基于此掩膜"),
        (f"② A 不对称 {v['asym']:.3f}（{g['asym']}）", res["desc"].get("asym", "")),
        (f"③ B 拉长 {v['ellip']:.2f} · 锐度 {v['bgrad']:.0f} · 过渡带 {v['bz']:.2f}（{g['ellip']}）",
         f"锐度 {g['bgrad']} ｜ 过渡带 {g['bz']}"),
        (f"④ C 色度散布 {v['c_hetero']:.2f}（{g['c_hetero']}）", res["desc"].get("c_hetero", "")),
        (f"⑤ E 纹理 LBP 非均匀 {v['tex']:.3f}（{g['tex']}）", res["desc"].get("tex", "")),
        (f"⑥ 尺寸 最大径 {v['diam_px']:.0f}px（占对角 {v['diam_rel']:.2f}，{g['diam_rel']}）",
         res["desc"].get("diam_rel", "")),
    ]
    y = 0.98
    for title, desc in items:
        ax.text(0.02, y, title, color="#F0F3F8", fontsize=10, fontweight="bold",
                transform=ax.transAxes)
        y -= 0.055
        ax.text(0.06, y, desc, color="#A8B2C4", fontsize=8.5, transform=ax.transAxes)
        y -= 0.055
    y -= 0.03
    ax.text(0.02, y, "总结", color="#F0F3F8", fontsize=10, fontweight="bold",
            transform=ax.transAxes)
    y -= 0.055
    for ln in (textwrap.wrap(res.get("summary", ""), width=34) or [""])[:2]:
        ax.text(0.06, y, ln, color="#A8B2C4", fontsize=8.5, transform=ax.transAxes)
        y -= 0.055
    ax.text(0.02, max(y, 0.02), "只做客观形态描述与相对分级，不构成诊断。",
            color="#7A8496", fontsize=8, transform=ax.transAxes)

    fig.suptitle("病灶指标分析图（全部量从预测掩膜与原图测出）",
                 color="#F0F3F8", fontsize=13, y=0.965)
    fig.savefig(out_path, dpi=140, facecolor=fig.get_facecolor())
    plt.close(fig)
