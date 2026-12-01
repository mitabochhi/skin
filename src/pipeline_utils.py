"""
公共工具：图像/掩膜读写、resize、基础增强。

被以下模块复用，避免各脚本重复实现：
- src/01_preprocess.py
- src/dataset.py（U-Net 训练）
- src/02_otsu_baseline.py
- src/05_demo_cli.py（终端版 Demo）
"""
from __future__ import annotations

import cv2
import numpy as np

from configs.config import AUG_CFG, IMG_SIZE, RANDOM_SEED

MASK_SUFFIX = "_segmentation"
IMG_EXTS = {".jpg", ".jpeg", ".png"}


# ============================================================
# 读写（兼容中文路径）
# ============================================================
def read_image(path) -> np.ndarray:
    """读图为 RGB uint8 (H,W,3)。"""
    buf = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"图像解码失败: {path}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def read_mask(path) -> np.ndarray:
    """读掩膜为二值 uint8 {0,1}。原图带抗锯齿灰边，统一 >127 二值化。"""
    m = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if m is None:
        raise ValueError(f"掩膜解码失败: {path}")
    return (m > 127).astype(np.uint8)


def save_rgb(path, img_rgb: np.ndarray, quality: int = 95) -> None:
    """保存 RGB 图为 jpg/png（按扩展名编码）。"""
    from pathlib import Path
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ext = path.suffix.lower()
    params = [cv2.IMWRITE_JPEG_QUALITY, quality] if ext in {".jpg", ".jpeg"} else []
    ok, buf = cv2.imencode(ext, cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR), params)
    if not ok:
        raise IOError(f"编码失败: {path}")
    buf.tofile(str(path))


def save_mask(path, mask01: np.ndarray) -> None:
    """掩膜存 0/255 PNG。"""
    from pathlib import Path
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(".png", (mask01.astype(np.uint8) * 255))
    if not ok:
        raise IOError(f"编码失败: {path}")
    buf.tofile(str(path))


# ============================================================
# 几何处理
# ============================================================
def resize_pair(img: np.ndarray, mask: np.ndarray, size: int = IMG_SIZE):
    """图像双线性 + 掩膜最近邻。返回 (img, mask01)。"""
    img_r = cv2.resize(img, (size, size), interpolation=cv2.INTER_LINEAR)
    mask_r = cv2.resize(mask, (size, size), interpolation=cv2.INTER_NEAREST)
    return img_r, mask_r.astype(np.uint8)


def to_3ch(mask01: np.ndarray) -> np.ndarray:
    """单通道掩膜转 3 通道 RGB，便于拼接预览图。"""
    return cv2.cvtColor((mask01.astype(np.uint8) * 255), cv2.COLOR_GRAY2RGB)


def overlay_mask(img_rgb: np.ndarray, mask01: np.ndarray,
                 color=(255, 60, 60), alpha: float = 0.45) -> np.ndarray:
    """把掩膜以半透明红色叠加到原图上，用于可视化对比。"""
    out = img_rgb.copy()
    m = mask01 > 0
    out[m] = (1 - alpha) * out[m].astype(np.float32) + alpha * np.array(color, np.float32)
    return np.clip(out, 0, 255).astype(np.uint8)


# ============================================================
# 基础增强
# ============================================================
def rand_affine(img: np.ndarray, mask: np.ndarray, cfg: dict,
                rng: np.random.Generator):
    """翻转 + 旋转 + 缩放。图像线性插值，掩膜最近邻（不污染 0/1）。"""
    h, w = img.shape[:2]

    if rng.random() < cfg["hflip_p"]:
        img, mask = cv2.flip(img, 1), cv2.flip(mask, 1)
    if rng.random() < cfg["vflip_p"]:
        img, mask = cv2.flip(img, 0), cv2.flip(mask, 0)

    angle = rng.uniform(-cfg["rotate_limit"], cfg["rotate_limit"])
    scale = 1.0 + rng.uniform(-cfg["scale_limit"], cfg["scale_limit"])
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, scale)

    img = cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_REFLECT_101)
    mask = cv2.warpAffine(mask, M, (w, h), flags=cv2.INTER_NEAREST,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    return img, mask


def rand_photometric(img: np.ndarray, cfg: dict, rng: np.random.Generator) -> np.ndarray:
    """亮度 / 对比度 / 色相 / 饱和度 / 高斯噪声。只改图像，不动掩膜。"""
    img_f = img.astype(np.float32)

    if cfg["brightness_limit"] > 0:
        img_f += rng.uniform(-1, 1) * cfg["brightness_limit"] * 255.0
    if cfg["contrast_limit"] > 0:
        alpha = 1.0 + rng.uniform(-1, 1) * cfg["contrast_limit"]
        img_f = (img_f - img_f.mean(axis=(0, 1), keepdims=True)) * alpha + \
                img_f.mean(axis=(0, 1), keepdims=True)

    img_u8 = np.clip(img_f, 0, 255).astype(np.uint8)

    hsv = cv2.cvtColor(img_u8, cv2.COLOR_RGB2HSV).astype(np.int16)
    dh = int(rng.integers(-cfg["hue_shift_limit"], cfg["hue_shift_limit"] + 1))
    ds = int(rng.integers(-cfg["sat_shift_limit"], cfg["sat_shift_limit"] + 1))
    hsv[..., 0] = np.clip(hsv[..., 0] + dh, 0, 179)
    hsv[..., 1] = np.clip(hsv[..., 1] + ds, 0, 255)
    img_u8 = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)

    if rng.random() < cfg["gauss_noise_p"]:
        noise = rng.normal(0, cfg["gauss_noise_std"], img_u8.shape)
        img_u8 = np.clip(img_u8.astype(np.float32) + noise, 0, 255).astype(np.uint8)

    return img_u8


def augment(img: np.ndarray, mask: np.ndarray, cfg: dict = AUG_CFG,
            rng: np.random.Generator | None = None):
    """训练集在线增强入口。返回 (img, mask01)。"""
    if rng is None:
        rng = np.random.default_rng(RANDOM_SEED)
    img, mask = rand_affine(img, mask, cfg, rng)
    img = rand_photometric(img, cfg, rng)
    return img, (mask > 0).astype(np.uint8)
