"""病灶良恶性分类推理模块（供 Demo 调用）。

模型：20_abcd_classify.py 训练的逻辑回归（四维 ABCD + 颜色/纹理补充量），
参数存在 outputs/abcd_classifier.json。输入只需要 图像 + 预测掩膜，
与门控/形态分析同口径（不看 GT）。

重要边界：模型 val AUC 0.753、灵敏度 90% 时特异度仅 0.43，
只能作为"提示人工复核"的参考，不能当诊断结论使用。
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

try:
    from configs.config import OUTPUT_DIR
    from src import lesion_analysis as la
except ImportError:                       # 直接以脚本方式运行本文件时
    OUTPUT_DIR = Path(__file__).resolve().parent.parent / "outputs"
    import lesion_analysis as la

MODEL_PATH = OUTPUT_DIR / "abcd_classifier.json"

NAME_CN = {
    "asym": "不对称度", "ellip": "椭圆度", "bgrad": "边界锐度",
    "c_hetero": "颜色散布", "diam_rel": "相对尺寸",
    "std_a": "色度变异", "dE": "与皮肤色差", "glcm_con": "纹理粗糙度",
    "solidity": "边界凹陷", "rim_dE": "边缘色差", "ncolor": "颜色簇数",
}

_MODEL = None


def _load() -> dict:
    global _MODEL
    if _MODEL is None:
        _MODEL = json.loads(MODEL_PATH.read_text(encoding="utf-8"))
    return _MODEL


def classify(img_rgb: np.ndarray, mask: np.ndarray, base_values: dict) -> dict | None:
    """图像 + 预测掩膜 + analyze() 的连续量 → 分类结果。

    返回 dict(label, prob, reason)；特征不齐或模型文件缺失时返回 None。
    """
    try:
        mdl = _load()
    except FileNotFoundError:
        return None

    ext = la.extended_features(img_rgb, mask)
    feats = mdl["features"]
    x = []
    for f in feats:
        v = base_values.get(f, ext.get(f, float("nan")))
        x.append(float(v))
    if not np.isfinite(x).all():
        return None

    z = (np.asarray(x) - np.asarray(mdl["mean"])) / np.asarray(mdl["scale"])
    logit = float(z @ np.asarray(mdl["coef"]) + mdl["intercept"])
    p = 1.0 / (1.0 + np.exp(-logit))

    contrib = z * np.asarray(mdl["coef"])
    top = np.argsort(-np.abs(contrib))[:2]
    reason = "、".join(
        f"{NAME_CN.get(feats[i], feats[i])}{'偏高' if z[i] > 0 else '偏低'}" for i in top)

    # 四特征加权公式得分（老师要求①：公式 → 分类结论）
    formula_line = None
    formula = mdl.get("formula")
    if formula:
        cuts = getattr(la, "CUTS", None)
        if cuts:
            lv = {"低": 0.0, "中": 1.0, "高": 2.0}
            g = {k: lv.get(la._grade(k, base_values.get(k, float("nan"))), np.nan)
                 for k in ("asym", "ellip", "bgrad", "c_hetero", "diam_rel")}
            dims = {
                "A": g["asym"],
                "B": np.nanmean([g["ellip"], g["bgrad"]]),
                "C": g["c_hetero"],
                "D": g["diam_rel"],
            }
            if np.isfinite(list(dims.values())).all():
                parts = []
                for key, cn, auc in (("lit", "文献权重", formula["lit"]["auc_val"]),
                                     ("data", "数据权重", formula["data"]["auc_val"])):
                    w = formula[key]["weights"]
                    sc = sum(dims[d] * w[d] for d in ("A", "B", "C", "D")) / sum(w.values())
                    verdict = "恶性" if sc >= formula[key]["threshold"] else "良性"
                    parts.append(f"{cn} {sc:.2f}→{verdict}")
                formula_line = (f"[公式] 四特征得分（A={dims['A']:.0f} B={dims['B']:.1f} "
                                f"C={dims['C']:.0f} D={dims['D']:.0f}）｜"
                                + " / ".join(parts))

    return {
        "prob": float(p),
        "label": "恶性" if p >= mdl["threshold"] else "良性",
        "reason": reason,
        "model_auc": mdl.get("auc_val"),
        "formula_line": formula_line,
    }


def format_line(r: dict) -> str:
    base = (f"[分类] 可能恶性概率 {r['prob']:.2f} → {r['label']}"
            f"（主要依据：{r['reason']}）｜模型 val AUC {r['model_auc']:.2f}，"
            f"仅作复核提示，非诊断")
    fl = r.get("formula_line")
    return f"{base}\n      {fl}" if fl else base
