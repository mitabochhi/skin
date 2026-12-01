"""
病灶形态学分析（Lesion Analysis）—— "分析系统"的第二层

第一层 quality_gate：判断"这张分割结果可不可信"（自检）
第二层 本模块  ：描述"这个病灶长什么样"（分析输出）

四个维度沿用皮肤镜 ABCD 规则的客观可量化部分：
    A  Asymmetry   绕质心径向距离不对称（r(θ) vs r(θ+π)）
    B  Border      形状拉长度（拟合椭圆长短轴比）+ 边界锐度（边界带梯度）
    C  Color       病灶内色度散布 ÷ 周围皮肤（颜色多样性，图内相对量）
    D  Diameter    最大径（像素）+ 占图像对角线比例

为什么 B 不用圆度/实度
--------------------------------------------------------------
最初 B 用的是圆度 P²/4πA 和实度 area/hull_area，在 val 519 张上拿预测掩膜与
GT 掩膜对照，两者与 GT 的 Spearman ρ 只有 0.185 / 0.236，三档一致率 39% / 35%
（三档随机基线是 33%），换成 GT 侧阈值还更低，说明不是阈值问题而是指标失效。

原因：分割网络输出的轮廓系统性偏平滑，真实边界上的凹口、分叶被填平，所以
"从预测掩膜测边界曲折度"测到的是模型平滑后的轮廓，不是病灶本身的边界。
对照实验：椭圆长短轴比 ρ=0.908、边界带梯度 ρ=0.896，而曲折度（周长/凸包周长）
ρ=0.027 —— 整体形状和锐度可从预测恢复，细节曲折度不能。

因此 B 改为两个能可靠恢复的量：整体形状（拉长/椭圆）与边界锐度。
"边界呈锯齿/分叶"这类需要精确边界的描述不再输出，因为无法从分割结果可信地得到。

只做客观描述与相对分级，不下诊断结论（无病理标签，不能下）。
分级阈值来自 ISIC val 519 张的三分位，属于"相对这批数据"的分档。
"""
from __future__ import annotations

import cv2
import numpy as np

try:                                  # 包内导入（脚本从项目根运行）
    from src import quality_gate as qg
except ImportError:                   # 直接跑本文件时
    import quality_gate as qg

# ---------------------------------------------------------------- 分级阈值
# 由 18_calibrate_lesion.py 在 val 519 张上按三分位标定后覆盖
# tex / bz 由 24_calibrate_new_features.py 同口径标定
CUTS = {
    "asym":     (0.082, 0.139),
    "ellip":    (1.310, 1.560),
    "bgrad":    (24.916, 41.092),
    "c_hetero": (1.399, 2.002),
    "diam_rel": (0.258, 0.477),
    "tex":      (0.241, 0.285),    # 24 号脚本 val 519 张三分位标定
    "bz":       (0.626, 0.756),   # 同上
}
LEVELS = ("低", "中", "高")

DESC = {
    "asym": {
        "低": "形状接近对称，两半轮廓相当",
        "中": "轻度不对称，一侧略有外扩",
        "高": "明显不对称，两半轮廓差异大",
    },
    "ellip": {
        "低": "整体接近圆形",
        "中": "略呈椭圆，有轻微方向性",
        "高": "明显拉长，呈长条形",
    },
    "bgrad": {
        "低": "边界过渡模糊，轮廓呈渐变",
        "中": "边界过渡中等，轮廓基本可辨",
        "高": "边界锐利，与皮肤分界清楚",
    },
    "c_hetero": {
        "低": "颜色均匀，单一色调",
        "中": "颜色有一定变化，可见两三种色调",
        "高": "颜色混杂，多种色调交织",
    },
    "diam_rel": {
        "低": "占画面比例小",
        "中": "占画面比例中等",
        "高": "占据画面大部分",
    },
    "tex": {
        "低": "纹理细腻均匀",
        "中": "纹理结构中等",
        "高": "纹理粗乱，结构不均",
    },
    "bz": {
        "低": "过渡带干净整齐",
        "中": "过渡带有一定杂乱",
        "高": "过渡带杂乱（色素网/锯齿感强）",
    },
}


def _grade(key: str, val: float) -> str:
    """按阈值分三档。"""
    if not np.isfinite(val):
        return "—"
    lo, hi = CUTS[key]
    if val < lo:
        return "低"
    return "中" if val < hi else "高"


def _radial_asym(mask: np.ndarray, nb: int = 180) -> float:
    """A：绕质心的径向距离不对称。

    把轮廓按极角分 180 个扇区，每区取最远点半径 r(θ)，比较 r(θ) 与 r(θ+π)
    的平均相对差。1.0 = 两侧完全对称。

    为什么不用"180° 旋转重叠损失（1−IoU）"：那个量把面积差异也算进去，
    对边界细节敏感，与 GT 的 ρ 只有 0.654；径向差只看"两边伸出去多远"，
    ρ 提到 0.786（val 519 实测）。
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
    if ok.sum() < nb * 0.8:                      # 轮廓点稀疏时插值补全
        prof = np.interp(np.arange(nb), np.nonzero(ok)[0], prof[ok])
    elif not ok.all():
        prof[~ok] = np.median(prof[ok])

    half = nb // 2
    d = np.abs(prof[:half] - prof[half:][::-1])
    return float(np.mean(d) / (np.mean(prof) + 1e-6))


def _ellipse_ratio(mask: np.ndarray) -> float:
    """拟合椭圆的长短轴比。1.0 = 正圆，越大越拉长。

    只依赖面积分布的二阶特征，对边界细节不敏感——这正是它能从预测掩膜
    可靠恢复的原因（与 GT 的 ρ=0.908）。
    """
    m = (mask > 0).astype(np.uint8)
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cnts:
        return float("nan")
    c = max(cnts, key=cv2.contourArea)
    if len(c) < 5:
        return float("nan")
    (_, _), (MA, ma), _ = cv2.fitEllipse(c)
    if ma <= 0:
        return float("nan")
    return float(max(MA, ma) / min(MA, ma))


def _diameter(mask: np.ndarray) -> tuple[float, float]:
    """最大径（像素）与其占图像对角线的比例。

    在凸包顶点上取两两最远点。凸包点数通常 < 100，O(n²) 可接受。
    """
    m = (mask > 0).astype(np.uint8)
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cnts:
        return float("nan"), float("nan")
    hull = cv2.convexHull(max(cnts, key=cv2.contourArea)).reshape(-1, 2)
    if len(hull) < 2:
        return float("nan"), float("nan")
    diff = hull[:, None, :] - hull[None, :, :]
    d = np.sqrt((diff ** 2).sum(-1))
    dmax = float(d.max())
    h, w = m.shape
    diag = float(np.hypot(h, w))
    return dmax, dmax / diag


def _tex_rough(img_rgb: np.ndarray, mask: np.ndarray) -> float:
    """纹理粗细（2026-11 新增特征 1）：病灶内 LBP 非均匀模式占比。

    做法：灰度图上取 8 邻域、半径 1 的"均匀"LBP，统计病灶内部（腐蚀后，
    避开边界）非均匀纹理模式（label == P+1）所占比例。取值 0-1，越高越粗乱。
    为什么用 LBP 而不是已有的 glcm_con：glcm 只看灰度跳变幅度，LBP 看局部
    结构模式（斑点/网状/条纹），两者互补；且 LBP 对光照平移稳健。
    数据来源只有图像本身（ISIC Task1 无临床元数据），符合"按数据集里有的
    数据加特征"的约束。
    """
    from skimage.feature import local_binary_pattern

    m = (mask > 0).astype(np.uint8)
    inner = cv2.erode(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    if inner.sum() < 30:
        return float("nan")
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    lbp = local_binary_pattern(gray, P=8, R=1, method="uniform")
    vals = lbp[inner > 0]
    return float((vals >= 8).mean())          # label 9 = 非均匀模式


def _border_busy(img_rgb: np.ndarray, mask: np.ndarray) -> float:
    """边界带杂乱度（2026-11 新增特征 2）：边界过渡带内梯度幅值的变异系数。

    做法：取掩膜外扩/内收形成的环形过渡带，在该带内算灰度梯度幅值的
    std/mean。bgrad 量的是"边界有多陡"（均值），本特征量的是"过渡带内部
    有多乱"（波动）——色素网、锯齿状过渡、毛发都会抬高它。
    为什么不从掩膜轮廓测曲折度：模块开头记录过，预测掩膜的轮廓被网络系统
    性平滑（曲折度 ρ=0.027 已证伪），所以这里完全基于图像灰度，不依赖
    轮廓细节的恢复精度。
    """
    m = (mask > 0).astype(np.uint8)
    k7 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    band = (cv2.dilate(m, k7) > 0) & (cv2.erode(m, k7) == 0)
    if band.sum() < 30:
        return float("nan")
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    gmag = np.sqrt(gx ** 2 + gy ** 2)
    v = gmag[band]
    return float(v.std() / (v.mean() + 1e-6))


def extended_features(img_rgb: np.ndarray, mask: np.ndarray) -> dict:
    """分类用的补充量（颜色 + 纹理 + 凸度），不属于 ABCD 描述。

    为什么需要：20 号脚本实测四维对"良恶性"的判别力上限只有 AUC 0.71，
    C 的色度散布比与恶性几乎无关（AUC 0.47）。这里补四类更直接的证据：
      std_a / std_b  病灶内 Lab 色度标准差（颜色变异）
      dE             病灶与周围皮肤的色差（Lab 距离）
      glcm_con       病灶内灰度纹理对比度（结构不规则）
      solidity       实面积/凸包面积（边界凹陷程度）
      rim_dE         病灶内部 vs 边缘的色差（色素环）
      ncolor         病灶颜色簇数（Lab 上 k=3，占比 >12% 的簇）
    """
    from skimage.feature import graycomatrix, graycoprops

    m = (mask > 0).astype(np.uint8)
    out = {k: float("nan") for k in
           ("std_a", "std_b", "dE", "glcm_con", "solidity", "rim_dE", "ncolor",
            "radial_g", "radial_rough")}
    if m.sum() < qg.MIN_AREA_PX:
        return out

    lab = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    ki = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    ko = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    inner = cv2.erode(m, ki)
    ring = (cv2.dilate(m, ko) > 0) & (cv2.dilate(m, ki) == 0)
    if inner.sum() < 30 or ring.sum() < 30:
        return out

    a_in, b_in = lab[..., 1][inner > 0], lab[..., 2][inner > 0]
    sk = lab[ring]
    out["std_a"] = float(a_in.std())
    out["std_b"] = float(b_in.std())
    out["dE"] = float(np.hypot(a_in.mean() - sk[:, 1].mean(), b_in.mean() - sk[:, 2].mean()))

    # 颜色簇数：Lab 的 a/b 平面上 k=3，统计占比 > 12% 的簇
    xy = np.stack([a_in, b_in], 1)[::3].astype(np.float32)
    if len(xy) > 60:
        crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 0.5)
        _, lbl, _ = cv2.kmeans(xy, 3, None, crit, 3, cv2.KMEANS_PP_CENTERS)
        cnt = np.bincount(lbl.ravel(), minlength=3) / len(lbl)
        out["ncolor"] = float((cnt > 0.12).sum())

    # 周边 vs 中心色差（色素环）
    km = cv2.erode(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25)))
    if km.sum() > 30:
        out["rim_dE"] = float(np.hypot(a_in.mean() - lab[..., 1][km > 0].mean(),
                                       b_in.mean() - lab[..., 2][km > 0].mean()))

    # 灰度纹理
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    patch = np.zeros_like(gray)
    patch[inner > 0] = gray[inner > 0]
    gl = graycomatrix((patch // 8).astype(np.uint8), [1],
                      [0, np.pi / 4, np.pi / 2], levels=32, symmetric=True, normed=True)
    out["glcm_con"] = float(graycoprops(gl, "contrast").mean())

    # 边界凹陷：实面积 / 凸包面积
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if cnts:
        c = max(cnts, key=cv2.contourArea)
        hull_area = cv2.contourArea(cv2.convexHull(c))
        out["solidity"] = float(cv2.contourArea(c) / (hull_area + 1e-6))

    # ---- 径向色变剖面 v2（2026-11-24 优化版，本系统自设计的创新特征）----
    # 剖面：以病灶质心为原点，按半径等距切 6 个环，取每环平均亮度 L(k)。
    # 两个摘要量：
    #   radial_g     亮度-离心率相关强度 |corr(L, r)|。依据：良性痣由内到外
    #                亮度单调变化（径向梯度集中），黑色素瘤色素结构打乱单调性
    #                → 相关弱、值低。
    #   radial_rough 剖面粗糙度：L(k) 二阶差分均值 / 剖面极差。剖面越"折"越粗糙。
    # 注：v1（12 扇区角向变异系数 radial_dE）经 27 号脚本筛选证伪（GT 口径
    # AUC 0.584），本版为筛选后的替换设计。
    ys, xs = np.nonzero(m)
    cy, cx = ys.mean(), xs.mean()
    r = np.hypot(ys - cy, xs - cx)
    rmax = float(np.percentile(r, 95))
    if rmax > 1:
        Lv = lab[..., 0][ys, xs]
        if r.size >= 60 and float(r.std()) > 1e-3:
            c = np.corrcoef(Lv, r)[0, 1]
            if np.isfinite(c):
                out["radial_g"] = float(abs(c))
        rr = np.clip((r / rmax * 6).astype(int), 0, 5)
        prof = np.array([Lv[rr == i].mean() if (rr == i).sum() > 20 else np.nan
                         for i in range(6)])
        if np.isnan(prof).sum() == 0:
            rng = float(np.ptp(prof))
            if rng > 1e-3:
                out["radial_rough"] = float(np.abs(np.diff(prof, 2)).mean() / rng)
    return out


def analyze(img_rgb: np.ndarray, mask: np.ndarray) -> dict:
    """原图 + 掩膜（预测或 GT 均可）→ ABCD 四维描述 + 分级 + 一句话总结。"""
    m = (mask > 0).astype(np.uint8)
    f = qg.features(img_rgb, m)
    dmax, drel = _diameter(m) if m.sum() >= qg.MIN_AREA_PX else (float("nan"), float("nan"))

    vals = {
        "asym": _radial_asym(m) if m.sum() >= qg.MIN_AREA_PX else float("nan"),
        "ellip": _ellipse_ratio(m) if m.sum() >= qg.MIN_AREA_PX else float("nan"),
        "bgrad": f["boundary_grad"],
        "c_hetero": f["c_hetero"],
        "diam_px": dmax,
        "diam_rel": drel,
        "area_rel": f["area_rel"],
        "contrast": f["contrast"],
        "tex": _tex_rough(img_rgb, m),
        "bz": _border_busy(img_rgb, m),
    }
    grades = {k: _grade(k, vals[k]) for k in ("asym", "ellip", "bgrad", "c_hetero", "diam_rel", "tex", "bz")}

    # 一句话总结：边界锐度优先（决定这张图像证据是否充分），再报形态偏离
    parts = []
    if grades["bgrad"] == "低":
        parts.append("边界过渡模糊，轮廓渐变")
    if grades["asym"] == "高":
        parts.append("形状明显不对称")
    if grades["ellip"] == "高":
        parts.append("明显拉长")
    if grades["c_hetero"] == "高":
        parts.append("颜色混杂")
    if grades["tex"] == "高":
        parts.append("纹理粗乱")
    if not parts:
        if grades["asym"] == "低" and grades["c_hetero"] == "低" and grades["bgrad"] == "高":
            parts.append("形态规整、边界清晰")
        else:
            parts.append("形态整体规整，局部有轻度偏离")
    summary = "；".join(parts) + "。"

    return {
        "values": vals,
        "grades": grades,
        "summary": summary,
        "desc": {k: DESC[k][v] for k, v in grades.items() if v in DESC[k]},
    }


def format_lines(res: dict) -> list[str]:
    """终端多行输出。"""
    v, g = res["values"], res["grades"]

    def f2(x, nd=2):
        return "—" if not np.isfinite(x) else f"{x:.{nd}f}"

    return [
        f"A 不对称   旋转重叠损失 {f2(v['asym'])}                 {g['asym']}",
        f"B 边界     形状 {f2(v['ellip'])}（椭圆轴比）/ 锐度 {f2(v['bgrad'], 1)}  {g['bgrad']}",
        f"C 颜色     色度散布比 {f2(v['c_hetero'])}                  {g['c_hetero']}",
        f"D 尺寸     最大径 {f2(v['diam_px'], 0)} px（占对角线 {f2(v['diam_rel'])}）  {g['diam_rel']}",
        f"E 纹理     LBP 非均匀占比 {f2(v['tex'])}                  {g['tex']}",
        f"F 过渡带   梯度变异系数 {f2(v['bz'])}                    {g['bz']}",
        f"描述：{res['summary']}",
    ]


# ---------------------------------------------------------------- 可视化卡片
def draw_card(img_rgb: np.ndarray, mask: np.ndarray, res: dict, out_path: str) -> None:
    """四联图：A 对称轴 / B 椭圆与边界带 / C 颜色分布 / D 最大径，下方文字结论。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    for name in ("Microsoft YaHei", "SimHei", "DejaVu Sans"):
        try:
            matplotlib.rcParams["font.sans-serif"] = [name]
            break
        except Exception:
            continue
    matplotlib.rcParams["axes.unicode_minus"] = False

    m = (mask > 0).astype(np.uint8)
    v, g = res["values"], res["grades"]
    cont = m * 255

    fig, axes = plt.subplots(1, 4, figsize=(16, 4.6))
    for ax in axes:
        ax.axis("off")

    # A 对称
    ax = axes[0]
    ax.imshow(img_rgb)
    ax.contour(cont, levels=[127], colors="#00E5FF", linewidths=1.2)
    ys, xs = np.nonzero(m)
    if ys.size:
        cy, cx = ys.mean(), xs.mean()
        ax.plot(cx, cy, "y+", ms=12, mew=1.6)
        ax.set_title(f"A 不对称 = {v['asym']:.3f}（{g['asym']}）", fontsize=11)

    # B 椭圆拟合 + 边界带
    ax = axes[1]
    ax.imshow(img_rgb)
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
            ax.plot(ex, ey, color="#FFD166", lw=1.4, label="拟合椭圆")
            ax.legend(loc="lower right", fontsize=7, framealpha=0.3)
    ax.set_title(f"B 形状 {v['ellip']:.2f} / 锐度 {v['bgrad']:.0f}（{g['bgrad']}）", fontsize=11)

    # C 颜色分布
    ax = axes[2]
    lab = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    a, b = lab[..., 1] - 128, lab[..., 2] - 128
    inner = cv2.erode(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    k15 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    sel_in = inner > 0
    sel_out = ((cv2.dilate(m, k15) > 0) & (cv2.dilate(m, k3) == 0))
    ax.hexbin(a[sel_out], b[sel_out], gridsize=28, cmap="Greys", alpha=0.55,
              mincnt=1, label="皮肤", extent=[a.min(), a.max(), b.min(), b.max()])
    hb = ax.hexbin(a[sel_in], b[sel_in], gridsize=28, cmap="Oranges",
                   mincnt=1, label="病灶", extent=[a.min(), a.max(), b.min(), b.max()])
    fig.colorbar(hb, ax=ax, shrink=0.85)
    ax.set_xlabel("a*（红绿）", fontsize=9)
    ax.set_ylabel("b*（黄蓝）", fontsize=9)
    ax.set_title(f"C 色度散布比 = {v['c_hetero']:.2f}（{g['c_hetero']}）", fontsize=11)
    ax.legend(fontsize=8, loc="upper right", framealpha=0.3)
    ax.axis("on")
    ax.tick_params(labelsize=7)

    # D 最大径
    ax = axes[3]
    ax.imshow(img_rgb)
    if cnts:
        c = max(cnts, key=cv2.contourArea)
        hull = cv2.convexHull(c).reshape(-1, 2)
        diff = hull[:, None, :] - hull[None, :, :]
        d = np.sqrt((diff ** 2).sum(-1))
        i, j = np.unravel_index(np.argmax(d), d.shape)
        p1, p2 = hull[i], hull[j]
        ax.plot([p1[0], p2[0]], [p1[1], p2[1]], color="#FFD166", lw=1.6)
        ax.plot([p1[0], p2[0]], [p1[1], p2[1]], "o", color="#FFD166", ms=3)
    ax.set_title(f"D 最大径 = {v['diam_px']:.0f} px（{g['diam_rel']}）", fontsize=11)

    fig.suptitle(f"病灶形态学分析 · {res['summary']}", fontsize=13, y=0.98)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(out_path, dpi=130, bbox_inches="tight", facecolor="white")
    plt.close(fig)
