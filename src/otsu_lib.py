"""
Otsu 分割核心算法 + 指标函数。

被复用：
- src/02_otsu_baseline.py（批量评估）
- src/05_demo_cli.py（终端版单张推理）
"""
from __future__ import annotations

import cv2
import numpy as np


def otsu_segment(img_rgb: np.ndarray) -> np.ndarray:
    """
    对一张 RGB 图像做 Otsu 分割，返回二值掩膜 uint8 {0,1}。

    步骤：灰度 -> 3x3 高斯平滑 -> Otsu（取暗侧为前景）
          -> 开运算去点 + 闭运算填洞 -> 保留最大连通域
    """
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    blur = cv2.GaussianBlur(gray, (3, 3), 0)
    _, binary = cv2.threshold(blur, 0, 1, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)

    num, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    if num > 1:
        areas = stats[1:, cv2.CC_STAT_AREA]
        keep = 1 + int(np.argmax(areas))
        binary = (labels == keep).astype(np.uint8)
    return binary


def iou_dice(pred: np.ndarray, gt: np.ndarray) -> tuple[float, float]:
    """IoU 与 Dice。GT 与预测都为空时记 1.0（完全一致）。"""
    pred_b, gt_b = pred > 0, gt > 0
    inter = np.logical_and(pred_b, gt_b).sum()
    union = np.logical_or(pred_b, gt_b).sum()
    p, g = pred_b.sum(), gt_b.sum()
    iou = float(inter) / float(union) if union > 0 else 1.0
    dice = (2.0 * inter) / (p + g) if (p + g) > 0 else 1.0
    return iou, dice
