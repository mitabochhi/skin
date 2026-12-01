"""
第 1 步：ISIC 2018 数据预处理

流程
----
1. 扫描原始目录，按"文件名主干"把原图 (ISIC_xxxxxxx.jpg) 与
   掩膜 (ISIC_xxxxxxx_segmentation.png) 一一配对。
2. 用官方 Training 集（2596 对）按固定种子切 train / val。
   官方 Validation 集（102 对）作为独立 test 集留用（本周 demo 不参与训练）。
3. 统一 resize 到 256x256（图像双线性、掩膜最近邻），掩膜二值化为 0/1。
4. 训练集做在线基础增强（几何 + 光照 + 噪声），验证/测试集不做增强。
5. 落盘：
   - data/splits/{train,val,test}.txt   —— 文件名清单，保证可复现
   - data/processed/{split}/images/*.jpg + masks/*.png
   - data/previews/pair_check.png       —— 配对抽样检查
   - data/previews/aug_preview.png      —— 增强效果预览

用法
----
    python src/01_preprocess.py              # 完整跑一遍
    python src/01_preprocess.py --check      # 只做配对与统计检查，不写文件

可复现：固定种子 + 文件按 stem 排序后 shuffle，重复运行结果完全一致。
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from configs.config import (  # noqa: E402
    AUG_CFG, IMG_SIZE, PREVIEW_DIR, PROCESSED_DIR, RAW_DIRS,
    RANDOM_SEED, SPLIT_DIR, VAL_RATIO, ensure_dirs,
)
from src.pipeline_utils import (  # noqa: E402
    IMG_EXTS, MASK_SUFFIX, augment, overlay_mask, read_image, read_mask,
    resize_pair, save_mask, save_rgb, to_3ch,
)


def set_seed(seed: int = RANDOM_SEED) -> None:
    """固定 python / numpy 随机源。"""
    random.seed(seed)
    np.random.seed(seed)


# ============================================================
# 1. 配对
# ============================================================
def build_pairs(img_dir: Path, mask_dir: Path) -> list[dict]:
    """
    按文件名主干配对原图与掩膜。

    原图: ISIC_0000000.jpg
    掩膜: ISIC_0000000_segmentation.png
    主干 = 去掉扩展名、去掉 _segmentation 后缀

    返回按 stem 排序的 [{"stem", "image", "mask"}, ...]
    """
    if not img_dir.exists():
        raise FileNotFoundError(f"原图目录不存在: {img_dir}")
    if not mask_dir.exists():
        raise FileNotFoundError(f"掩膜目录不存在: {mask_dir}")

    images: dict[str, Path] = {}
    for p in sorted(img_dir.iterdir()):
        if p.is_file() and p.suffix.lower() in IMG_EXTS:
            images[p.stem] = p

    masks: dict[str, Path] = {}
    for p in sorted(mask_dir.iterdir()):
        if p.is_file() and p.suffix.lower() in IMG_EXTS:
            stem = p.stem
            if stem.endswith(MASK_SUFFIX):
                stem = stem[: -len(MASK_SUFFIX)]
            masks[stem] = p

    common = sorted(set(images) & set(masks))
    only_img = sorted(set(images) - set(masks))
    only_mask = sorted(set(masks) - set(images))

    print(f"    原图 {len(images):5d} | 掩膜 {len(masks):5d} | 配对成功 {len(common):5d}")
    if only_img:
        print(f"    [警告] {len(only_img)} 张原图无掩膜，示例: {only_img[:3]}")
    if only_mask:
        print(f"    [警告] {len(only_mask)} 张掩膜无原图，示例: {only_mask[:3]}")

    return [{"stem": s, "image": images[s], "mask": masks[s]} for s in common]


# ============================================================
# 2. 划分
# ============================================================
def split_train_val(pairs: list[dict], val_ratio: float = VAL_RATIO,
                    seed: int = RANDOM_SEED) -> tuple[list[dict], list[dict]]:
    """
    固定种子切 train / val。

    先按 stem 排序（消除文件系统返回顺序的不确定性），再用固定 seed 打乱，
    前 round(N*val_ratio) 个作为 val。同 seed 下结果完全一致。
    """
    items = sorted(pairs, key=lambda x: x["stem"])
    random.Random(seed).shuffle(items)
    n_val = int(round(len(items) * val_ratio))
    return items[n_val:], items[:n_val]


# ============================================================
# 3. 预览图
# ============================================================
def save_pair_grid(pairs: list[dict], out_path: Path, n: int = 4) -> None:
    """原始 原图 / 掩膜 / 红色叠加 三列网格，检查配对是否正确。"""
    rows = []
    for p in pairs[: min(n, len(pairs))]:
        img_r, mask_r = resize_pair(read_image(p["image"]), read_mask(p["mask"]))
        rows.append(np.hstack([img_r, to_3ch(mask_r), overlay_mask(img_r, mask_r)]))
    grid = cv2.resize(np.vstack(rows), None, fx=1.2, fy=1.2, interpolation=cv2.INTER_NEAREST)
    save_rgb(out_path, grid)
    print(f"    配对检查图 -> {out_path}")


def save_aug_preview(pairs: list[dict], out_path: Path,
                     n: int = AUG_CFG["num_preview"], copies: int = 3) -> None:
    """增强预览：每个样本两行（图像行 / 掩膜行），第 1 列是原始，后面是增强。"""
    rng = np.random.default_rng(RANDOM_SEED + 1)
    rows = []
    for p in pairs[: min(n, len(pairs))]:
        img_r, mask_r = resize_pair(read_image(p["image"]), read_mask(p["mask"]))
        imgs, masks = [img_r], [to_3ch(mask_r)]
        for _ in range(copies):
            a_img, a_mask = augment(img_r, mask_r, AUG_CFG, rng)
            imgs.append(a_img)
            masks.append(to_3ch(a_mask))
        rows.append(np.hstack(imgs))
        rows.append(np.hstack(masks))
    save_rgb(out_path, np.vstack(rows))
    print(f"    增强预览图 -> {out_path}")


# ============================================================
# 4. 主流程
# ============================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="只检查配对与统计，不写文件")
    args = ap.parse_args()

    set_seed(RANDOM_SEED)
    print("=" * 66)
    print(f"ISIC 2018 预处理 | seed={RANDOM_SEED} | img_size={IMG_SIZE} | val_ratio={VAL_RATIO}")
    print("=" * 66)

    print("\n[1/4] 配对")
    print("  训练集 (Training Input + Training GroundTruth):")
    train_pairs = build_pairs(RAW_DIRS["train_img"], RAW_DIRS["train_mask"])
    print("  官方验证集 (Validation Input + Validation GroundTruth):")
    test_pairs = build_pairs(RAW_DIRS["val_img"], RAW_DIRS["val_mask"])
    if not train_pairs:
        raise RuntimeError("训练集配对结果为 0，请检查 configs/config.py 里的 RAW_DIRS")

    train_set, val_set = split_train_val(train_pairs, VAL_RATIO, RANDOM_SEED)
    print(f"\n[2/4] 划分 -> train {len(train_set)} | val {len(val_set)} | test {len(test_pairs)}")
    print(f"  train 前 3: {[x['stem'] for x in train_set[:3]]}")
    print(f"  val   前 3: {[x['stem'] for x in val_set[:3]]}")

    if args.check:
        print("\n--check 模式：仅检查，不写文件。")
        return

    ensure_dirs()
    for name, items in [("train", train_set), ("val", val_set), ("test", test_pairs)]:
        with open(SPLIT_DIR / f"{name}.txt", "w", encoding="utf-8") as f:
            f.write("\n".join(x["stem"] for x in items) + "\n")
    print(f"\n[3/4] 划分清单 -> {SPLIT_DIR}")

    # 一次性确认 train/val 无重叠
    overlap = set(x["stem"] for x in train_set) & set(x["stem"] for x in val_set)
    assert not overlap, f"train/val 泄漏: {list(overlap)[:5]}"

    print(f"\n[4/4] resize 到 {IMG_SIZE}x{IMG_SIZE} 并保存")
    stats = {}
    for split_name, items in [("train", train_set), ("val", val_set), ("test", test_pairs)]:
        img_out = PROCESSED_DIR / split_name / "images"
        mask_out = PROCESSED_DIR / split_name / "masks"
        img_out.mkdir(parents=True, exist_ok=True)
        mask_out.mkdir(parents=True, exist_ok=True)

        ratios = []
        for i, it in enumerate(items):
            img_r, mask_r = resize_pair(read_image(it["image"]), read_mask(it["mask"]))
            save_rgb(img_out / f"{it['stem']}.jpg", img_r)
            save_mask(mask_out / f"{it['stem']}.png", mask_r)
            ratios.append(float(mask_r.mean()))
            if (i + 1) % 500 == 0 or (i + 1) == len(items):
                print(f"  {split_name}: {i + 1}/{len(items)}")

        r = np.array(ratios, dtype=np.float32)
        stats[split_name] = {
            "num_samples": len(items),
            "lesion_ratio_mean": float(r.mean()),
            "lesion_ratio_min": float(r.min()),
            "lesion_ratio_max": float(r.max()),
            "empty_mask_count": int((r == 0).sum()),
        }

    print("\n各 split 统计（病灶面积占比）：")
    for k, v in stats.items():
        print(f"  {k:5s} n={v['num_samples']:5d}  mean={v['lesion_ratio_mean']:.3f} "
              f"range=[{v['lesion_ratio_min']:.3f}, {v['lesion_ratio_max']:.3f}]  "
              f"空掩膜={v['empty_mask_count']}")

    with open(SPLIT_DIR / "stats.json", "w", encoding="utf-8") as f:
        json.dump({"seed": RANDOM_SEED, "img_size": IMG_SIZE, "val_ratio": VAL_RATIO,
                   "splits": stats}, f, indent=2, ensure_ascii=False)
    print(f"  统计 -> {SPLIT_DIR / 'stats.json'}")

    print("\n生成预览图：")
    save_pair_grid(train_set, PREVIEW_DIR / "pair_check.png", n=4)
    save_aug_preview(train_set, PREVIEW_DIR / "aug_preview.png")

    print("\n完成。下一步：python src/02_otsu_baseline.py")


if __name__ == "__main__":
    main()
