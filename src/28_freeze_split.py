"""第 28 步：冻结划分口径 → data/splits/split.json（周报反馈 11.25 落实项 1）。

口径（对应陆老师 11.25 反馈第一条）：
- ISIC 2018 Task1-2 官方 Training 2594 张（图像 + 官方掩膜）→ seed=42 切
  train 2075 / val 519（data/splits/train.txt / val.txt，可复现）；
- 官方 Validation_Input 100 张 = test.txt（与 train/val 零重叠，从未参与训练/调参）；
- 官方数据包无 lesion_id 元数据（仅图像、掩膜、ATTRIBUTION.txt），
  无法按病灶分组划分，已如实标注该局限。
"""
from __future__ import annotations

import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SPLITS = PROJECT_ROOT / "data" / "splits"
OUT = SPLITS / "split.json"

COUNTS = {
    "official_training": 2594,
    "official_validation": 100,
    "train": 2075,
    "val": 519,
    "test": 100,
}


def main() -> None:
    stems = {}
    for name in ("train", "val", "test"):
        lst = (SPLITS / f"{name}.txt").read_text(encoding="utf-8").split()
        stems[name] = sorted(lst)
        assert len(lst) == COUNTS[name], (name, len(lst))

    a, b, c = (set(stems[k]) for k in ("train", "val", "test"))
    assert not (a & b) and not (a & c) and not (b & c), "划分有重叠"
    assert len(a | b) == 2594, "train+val 应恰为官方 Training 2594 张"

    payload = {
        "seed": 42,
        "source": "ISIC 2018 Task1-2 官方数据包（Training 2594 / Validation 100）",
        "method": "官方 Training 2594 张按 seed=42 随机切 train/val；test=官方 Validation 全量",
        "no_lesion_id_note": "官方数据包不含 lesion_id 元数据（仅图像+掩膜+ATTRIBUTION.txt），"
                             "无法按病灶分组划分；同一病灶多图的风险无法在数据层面排除。",
        "counts": COUNTS,
        "label_coverage": {
            "note": "分类标签来自 ISIC 2017 Task3 官方三个标注文件合并"
                    "（Training 2000 / Validation 150 / Test 600），"
                    "2018 复用 2017 图像故标签可用；无标签图不进分类实验。",
            "labeled_total": 2450,
            "train_labeled": 1965,
            "val_labeled": 485,
            "unlabeled": 144,
            "feature_incomplete_dropped": 75,
            "eval_train": 1890,
            "eval_val": 465,
        },
        "stems": stems,
    }
    OUT.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"已冻结 → {OUT}")
    print("train/val/test:", len(a), len(b), len(c), "| 零重叠校验通过")


if __name__ == "__main__":
    main()
