"""把三种四特征公式的权重与阈值落盘到 abcd_classifier.json，供 demo 的 [公式] 行使用。"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_curve, roc_auc_score

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
from configs.config import OUTPUT_DIR, RANDOM_SEED  # noqa: E402

DIMS = ("A", "B", "C", "D")
LEVEL2SCORE = {"低": 0.0, "中": 1.0, "高": 2.0, "—": np.nan}
W_LIT = {"A": 1.3, "B": 0.1, "C": 0.5, "D": 0.5}


def dim_scores(df):
    out = pd.DataFrame(index=df.index)
    out["A"] = df["g_asym"].map(LEVEL2SCORE)
    out["B"] = (df["g_ellip"].map(LEVEL2SCORE) + df["g_bgrad"].map(LEVEL2SCORE)) / 2.0
    out["C"] = df["g_c_hetero"].map(LEVEL2SCORE)
    out["D"] = df["g_diam_rel"].map(LEVEL2SCORE)
    return out


def weighted_score(s, w):
    tot = sum(w.values())
    return (sum(s[k].fillna(0) * w[k] for k in DIMS) / tot).values


def youden_thr(y, score):
    fpr, tpr, thr = roc_curve(y, score)
    return float(thr[int(np.argmax(tpr - fpr))])


def main():
    df = pd.read_csv(OUTPUT_DIR / "abcd_classify_dataset.csv")
    tr, va = df[df.split == "train"], df[df.split == "val"]
    s_tr, s_va = dim_scores(tr), dim_scores(va)
    ok_tr = np.isfinite(s_tr[list(DIMS)].values).all(1)
    ok_va = np.isfinite(s_va[list(DIMS)].values).all(1)
    y_tr, y_va = tr.y.values, va.y.values

    out = {}
    # 文献权重 / 等权：阈值由 train Youden 标定
    for name, w in (("lit", W_LIT), ("eq", dict.fromkeys(DIMS, 1.0))):
        sc_tr, sc_va = weighted_score(s_tr, w), weighted_score(s_va, w)
        thr = youden_thr(y_tr, sc_tr)
        out[name] = dict(weights={k: float(v) for k, v in w.items()},
                         threshold=thr,
                         auc_val=round(float(roc_auc_score(y_va[ok_va], sc_va[ok_va])), 4))
    # 数据权重：train 上四维 LR 拟合，|coef| 归一化
    lr = LogisticRegression(class_weight="balanced", max_iter=2000)
    lr.fit(s_tr[list(DIMS)].values[ok_tr], y_tr[ok_tr])
    w_data = {k: float(v) for k, v in zip(DIMS, np.abs(lr.coef_[0]))}
    w_sum = sum(w_data.values())
    w_data = {k: v / w_sum for k, v in w_data.items()}
    sc_tr, sc_va = weighted_score(s_tr, w_data), weighted_score(s_va, w_data)
    thr = youden_thr(y_tr, sc_tr)
    out["data"] = dict(weights={k: round(v, 4) for k, v in w_data.items()},
                       threshold=thr,
                       auc_val=round(float(roc_auc_score(y_va[ok_va], sc_va[ok_va])), 4))

    mp = OUTPUT_DIR / "abcd_classifier.json"
    mdl = json.loads(mp.read_text(encoding="utf-8"))
    mdl["formula"] = out
    mp.write_text(json.dumps(mdl, ensure_ascii=False, indent=2), encoding="utf-8")
    for k, v in out.items():
        print(k, "weights", {d: round(w, 2) for d, w in v["weights"].items()},
              "thr", round(v["threshold"], 3), "AUC_val", v["auc_val"])


if __name__ == "__main__":
    main()
