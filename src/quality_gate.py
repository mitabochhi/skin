"""
质量门控（Quality Gate）—— 无 GT 情况下预估"这张图能分多好"

用途：推理结束后，只看图像 + 预测掩膜，输出 4 个可解释形态量 + 一档可信度。
    不依赖 GT，因此可以放进 Demo / 真实使用场景。

四个量（口径与 07_feature_quant.py / 12_feature_c.py 一致）：
    A  asym      绕质心径向距离不对称（r(θ) vs r(θ+π)）
    B  compact   P²/4πA 圆度 + solidity；**已淘汰**，见下
    C  c_hetero  病灶内 Lab 色度散布 ÷ 周围皮肤色度散布（图内相对量，抗白平衡）
    D  contrast  病灶内 vs 皮肤环的 Lab-L 亮度差（浅色病变的量化）

为什么 B 不再输出：19_test_lesion 在 val 519 张上把预测掩膜与 GT 掩膜对照，
圆度/实度与 GT 的 ρ 只有 0.185 / 0.236（三档一致率 35~39%，随机基线 33%），
测到的是模型平滑后的轮廓而不是病灶边界。形态描述改由 lesion_analysis 负责
（椭圆轴比 ρ=0.908 + 边界锐度 ρ=0.896）。此处仍保留 features() 里的计算，
仅为兼容旧脚本，不再进入任何输出。

为什么推理只按 contrast 分档：在 ISIC val 519 张上把它与逐图 IoU 对齐后，
contrast 的 |ρ| = 0.53 远高于 A/B/C（0.16~0.22），是误差第一主因。
A/C 作为解释性描述，不参与分档。

为什么是这四个：在 ISIC val 519 张上把它们逐一对齐逐图 IoU 后，
contrast 的 |ρ| = 0.53 远高于 A/B/C（0.16~0.19），是误差第一主因；
boundary_grad 次之（0.33）。所以门控用 contrast 分档，A/B/C 作为解释性描述。

阈值标定：val 519 张的预测侧 contrast 分位数 q40=15.59、q60=22.43。
    警告档（n=208, 40%）IoU 均值 0.765，含 14/15 张严重失败（93%）
    注意档（n=103, 20%）IoU 均值 0.854，严重失败 0
    可信档（n=208, 40%）IoU 均值 0.887，严重失败 1
"""
from __future__ import annotations

import cv2
import numpy as np

# val 519 张标定的对比度分档阈值（Lab-L 亮度差）
CONTRAST_WARN = 15.59
CONTRAST_OK = 22.43

# 各档在 val 上的实测 IoU（用于给用户一个预期区间）
REF_IOU = {"警告": (0.66, 0.82, 0.765),
           "注意": (0.79, 0.88, 0.854),
           "可信": (0.82, 0.93, 0.887)}

K_IN, K_OUT = 7, 25      # 腐蚀/膨胀核，与 06_error_analysis.py 一致
MIN_AREA_PX = 30         # 与 07/12 一致：太小的病灶形状指标不可靠


# ---------------------------------------------------------------- 基础量
def _inner_ring(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """病灶核心（腐蚀 7px）与周围皮肤环（膨胀 25px − 膨胀 7px）。"""
    ki = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (K_IN, K_IN))
    ko = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (K_OUT, K_OUT))
    inner = cv2.erode(mask, ki, iterations=1)
    outer = cv2.dilate(mask, ko, iterations=1)
    ring = (outer > 0) & (cv2.dilate(mask, ki, iterations=1) == 0)
    return inner, ring


def _asymmetry(mask: np.ndarray, nb: int = 180) -> float:
    """A：绕质心的径向距离不对称。

    按极角分 180 个扇区，每区取最远点半径 r(θ)，比较 r(θ) 与 r(θ+π) 的平均相对差。
    与 lesion_analysis 同一口径（该量在 val 519 张上与 GT 的 ρ=0.786；
    旧的"1−IoU(rot180)"口径只有 0.654，已弃用）。

    必须绕质心而非图像中心：病灶很少长在正中，绕图像中心转会用"位移"污染"不对称"。
    """
    m = (mask > 0).astype(np.uint8)
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cnts:
        return float("nan")
    c = max(cnts, key=cv2.contourArea)
    if len(c) < 20:
        return float("nan")
    pts = c[:, 0, :].astype(np.float32)
    cx, cy = pts[:, 0].mean(), pts[:, 1].mean()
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

    half = nb // 2
    d = np.abs(prof[:half] - prof[half:][::-1])
    return float(np.mean(d) / (np.mean(prof) + 1e-6))


def _hetero(lab: np.ndarray, region: np.ndarray) -> float:
    """区域内像素到该区域中位色的平均欧氏距离（与 12_feature_c.py 同口径）。"""
    px = lab[region > 0]
    if px.shape[0] < MIN_AREA_PX:
        return float("nan")
    feats = px[:, 1:]                       # 只用 a/b 色度
    med = np.median(feats, axis=0)
    return float(np.mean(np.linalg.norm(feats - med, axis=1)))


def _border(mask: np.ndarray) -> tuple[float, float]:
    """B：圆度 P²/4πA 与 solidity。"""
    m = (mask > 0).astype(np.uint8)
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cnts:
        return float("nan"), float("nan")
    c = max(cnts, key=cv2.contourArea)
    area = float(cv2.contourArea(c))
    peri = float(cv2.arcLength(c, True))
    compact = peri ** 2 / (4 * np.pi * area) if area > 0 else float("nan")
    hull_area = float(cv2.contourArea(cv2.convexHull(c)))
    solidity = area / hull_area if hull_area > 0 else float("nan")
    return float(compact), float(solidity)


# ---------------------------------------------------------------- 主函数
def features(img_rgb: np.ndarray, mask: np.ndarray) -> dict:
    """图像 + 任意掩膜（GT 或预测）→ 四个可解释量。"""
    m = (mask > 0).astype(np.uint8)
    out = dict(asym=np.nan, compact=np.nan, solidity=np.nan,
               c_hetero=np.nan, contrast=np.nan, boundary_grad=np.nan,
               area_rel=float(m.mean()))
    if m.sum() < 30:
        return out

    out["asym"] = _asymmetry(m)
    out["compact"], out["solidity"] = _border(m)

    lab = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    lab[..., 1] -= 128.0                    # a/b 减回中心 0，算距离时不带常数漂移
    lab[..., 2] -= 128.0
    lab_l = lab[..., 0] * (100.0 / 255.0)   # L 归一到 0–100

    # D 亮度对比度：inner 腐蚀 7 / ring 膨胀 25−膨胀 7（06_error_analysis 口径）
    inner, ring = _inner_ring(m)
    if inner.sum() >= 10 and ring.sum() >= 10:
        out["contrast"] = float(abs(lab_l[inner > 0].mean() - lab_l[ring > 0].mean()))

    # C 色度散布比：inner 腐蚀 5 / ring 膨胀 15−膨胀 3（12_feature_c 口径）
    k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    k5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    k15 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    h_in = _hetero(lab, cv2.erode(m, k5))
    ring_c = ((cv2.dilate(m, k15) > 0) & (cv2.dilate(m, k3) == 0)).astype(np.uint8)
    h_out = _hetero(lab, ring_c)
    if np.isfinite(h_in) and np.isfinite(h_out):
        out["c_hetero"] = float(h_in / (h_out + 0.5))   # eps 防皮肤近乎均匀时分母爆炸

    # 边界带梯度
    b3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    band = (cv2.dilate(m, b3) > 0) & (cv2.erode(m, b3) == 0)
    if band.sum() > 0:
        gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        out["boundary_grad"] = float(np.sqrt(gx ** 2 + gy ** 2)[band].mean())
    return out


def gate(img_rgb: np.ndarray, pred_mask: np.ndarray) -> dict:
    """推理后用：返回特征 + 可信度档位 + 预估 IoU 区间 + 归因说明。"""
    f = features(img_rgb, pred_mask)
    c = f["contrast"]
    if not np.isfinite(c):
        return dict(**f, level="无法判定", est_iou=None, reason="病灶区域过小，无法计算对比度")

    if c < CONTRAST_WARN:
        level = "警告"
        reason = "病灶与皮肤亮度差小（浅色病变），可分性弱"
    elif c < CONTRAST_OK:
        level = "注意"
        reason = "亮度差偏低，病灶与皮肤的可分性一般"
    else:
        level = "可信"
        reason = "亮度差充分，病灶与周围皮肤可分"

    lo, hi, mu = REF_IOU[level]
    out = {
        **f,
        "level": level,
        "est_iou": (lo, hi, mu),
        "reason": reason,
    }
    # 附加提示已移除：A（不对称）与逐图 IoU 的相关只有 −0.12，
    # 不支持"形状不对称会更难分"这一说法，不做无依据的提示。
    return out


def format_line(g: dict) -> str:
    """一行终端输出。"""
    def f1(x, nd=2):
        return "—" if not np.isfinite(x) else f"{x:.{nd}f}"

    s = (f"C 色度散布={f1(g['c_hetero'])} 对比度={f1(g['contrast'],1)}")
    if g["est_iou"] is None:
        return f"{s} | 门控：{g['level']}"
    lo, hi, mu = g["est_iou"]
    return f"{s} | 门控：{g['level']}（预估 IoU {lo:.2f}–{hi:.2f}，均值 {mu:.3f}）"
