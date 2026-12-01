# -*- coding: utf-8 -*-
"""Grad-CAM 热力图：U-Net 分割网络的判别区域可视化。

方法：对 decoder 最深层特征（blocks[0] 输出，256ch @ 16x16）挂前向/反向钩子，
以预测掩膜区域内的分割 logit 总和为目标做反向传播，GAP 梯度加权各通道，
ReLU 后得到 16x16 CAM，放大回 256 并以 JET 伪彩叠加原图。

用法：
    python src/23_gradcam.py                     # 跑默认 4 个展示病例
    python src/23_gradcam.py <img1> <img2> ...   # 指定图片
"""
from __future__ import annotations
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import segmentation_models_pytorch as smp

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
from configs.config import CHECKPOINT_DIR, IMG_SIZE, OUTPUT_DIR  # noqa: E402
from src.pipeline_utils import read_image, resize_pair, save_rgb  # noqa: E402

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

PREVIEW = OUTPUT_DIR / "previews"

DEFAULT_CASES = [
    r"E:\Desktop\ISIC_2018_Task_1\ISIC2018_Task1-2_Training_Input\ISIC2018_Task1-2_Training_Input\ISIC_0000000.jpg",
    r"E:\Desktop\ISIC_2018_Task_1\ISIC2018_Task1-2_Training_Input\ISIC2018_Task1-2_Training_Input\ISIC_0009944.jpg",
    r"E:\Desktop\ISIC_2018_Task_1\ISIC2018_Task1-2_Training_Input\ISIC2018_Task1-2_Training_Input\ISIC_0011112.jpg",
    r"E:\Desktop\ISIC_2018_Task_1\ISIC2018_Task1-2_Training_Input\ISIC2018_Task1-2_Training_Input\ISIC_0012810.jpg",
]

FEATS: dict = {}   # {"act": tensor, "grad": tensor}


def load_model() -> smp.Unet:
    ck = torch.load(CHECKPOINT_DIR / "unet_best.pth", map_location=DEVICE, weights_only=False)
    model = smp.Unet(encoder_name=ck.get("encoder", "resnet34"), encoder_weights=None,
                     in_channels=3, classes=1).to(DEVICE)
    model.load_state_dict(ck["model"])
    model.eval()
    return model


def gradcam(model: smp.Unet, img_rgb: np.ndarray) -> np.ndarray:
    """RGB uint8 -> CAM 热力图 (IMG_SIZE, IMG_SIZE) float 0~1。"""
    img_r, _ = resize_pair(img_rgb, np.zeros(img_rgb.shape[:2], np.uint8), IMG_SIZE)
    x = torch.from_numpy(img_r.transpose(2, 0, 1).astype(np.float32) / 255.0)[None].to(DEVICE)
    x.requires_grad_(False)

    target_block = model.decoder.blocks[0]

    def fwd_hook(_m, _inp, out):
        FEATS["act"] = out.detach()
        out.register_hook(lambda g: FEATS.__setitem__("grad", g.detach()))

    h = target_block.register_forward_hook(fwd_hook)
    try:
        logits = model(x)                       # (1,1,256,256)
        pred = (torch.sigmoid(logits) > 0.5).float()
        if pred.sum() < 1:                      # 空掩膜兜底：用全体 logit
            loss = logits.mean()
        else:
            loss = (logits.squeeze(1) * pred.squeeze(1)).sum() / pred.sum()
        model.zero_grad(set_to_none=True)
        loss.backward()

        act = FEATS["act"][0]                   # (C,h,w)
        grad = FEATS["grad"][0]                 # (C,h,w)
        w = grad.mean(dim=(1, 2))               # GAP → (C,)
        cam = torch.relu((w[:, None, None] * act).sum(0))
        cam = cam - cam.min()
        if cam.max() > 0:
            cam = cam / cam.max()
        return cam.cpu().numpy()
    finally:
        h.remove()


def overlay(img_rgb: np.ndarray, cam: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    """CAM 叠加到原图（原图缩到 IMG_SIZE）。"""
    img_r, _ = resize_pair(img_rgb, np.zeros(img_rgb.shape[:2], np.uint8), IMG_SIZE)
    hm = cv2.resize(cam, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_LINEAR)
    hm8 = (np.clip(hm, 0, 1) * 255).astype(np.uint8)
    heat = cv2.applyColorMap(hm8, cv2.COLORMAP_JET)[:, :, ::-1]      # BGR→RGB
    out = (img_r.astype(np.float32) * (1 - alpha) + heat.astype(np.float32) * alpha)
    return out.clip(0, 255).astype(np.uint8)


def main() -> None:
    cases = [Path(p) for p in (sys.argv[1:] or DEFAULT_CASES)]
    model = load_model()
    print(f"模型加载完成（unet_best.pth, device={DEVICE}）")

    panels = []
    for p in cases:
        img = read_image(p)
        cam = gradcam(model, img)
        ov = overlay(img, cam)
        # 双联：原图 | 热力图叠加
        img_r, _ = resize_pair(img, np.zeros(img.shape[:2], np.uint8), IMG_SIZE)
        panel = np.concatenate([img_r, ov], axis=1)
        panels.append(panel)
        stem = p.stem
        save_rgb(PREVIEW / f"gradcam_{stem}.png", panel)
        print(f"  {stem}: CAM 完成 → outputs/previews/gradcam_{stem}.png")

    gap = np.full((6, panels[0].shape[1], 3), 255, np.uint8)
    strip = np.concatenate([p for p in panels], axis=0) if False else \
        np.concatenate([np.concatenate([p, gap], axis=0) for p in panels[:-1]] + [panels[-1]], axis=0)
    save_rgb(PREVIEW / "gradcam_cases.png", strip)
    print(f"汇总：outputs/previews/gradcam_cases.png  {strip.shape[1]}x{strip.shape[0]}")


if __name__ == "__main__":
    main()
