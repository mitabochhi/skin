"""
全局配置：路径 + 超参 + 随机种子。

所有脚本（01 预处理 / 02 Otsu / 03 U-Net / 04 Demo）都从这里读配置，
改路径或超参只改这一个文件。
"""
from pathlib import Path

# ============================================================
# 1. 路径
# ============================================================
# ISIC 2018 Task1 原始数据根目录（官方下载解压后的目录）
DATA_ROOT = Path(r"E:\Desktop\ISIC_2018_Task_1")

# 原始子目录：官方压缩包解压后是"套娃"结构，目录名重复一层
RAW_DIRS = {
    "train_img":   DATA_ROOT / "ISIC2018_Task1-2_Training_Input" / "ISIC2018_Task1-2_Training_Input",
    "train_mask":  DATA_ROOT / "ISIC2018_Task1_Training_GroundTruth" / "ISIC2018_Task1_Training_GroundTruth",
    "val_img":     DATA_ROOT / "ISIC2018_Task1-2_Validation_Input" / "ISIC2018_Task1-2_Validation_Input",
    "val_mask":    DATA_ROOT / "ISIC2018_Task1_Validation_GroundTruth" / "ISIC2018_Task1_Validation_GroundTruth",
    "test_img":    DATA_ROOT / "ISIC2018_Task1-2_Test_Input" / "ISIC2018_Task1-2_Test_Input",
}

# 病灶分类标签（ISIC 2017 Task3 官方标注，与分割图像 image_id 同源）
# 7 类 HAM10000 标签对不上本批图像：本批是 2017 版 ISIC 数据（ISIC_0000xxx）
LABEL_DIR = DATA_ROOT / "ISIC2017_ClassLabels"
LABEL_FILES = [
    "ISIC-2017_Training_Part3_GroundTruth.csv",
    "ISIC-2017_Validation_Part3_GroundTruth.csv",
    "ISIC-2017_Test_v2_Part3_GroundTruth.csv",
]

# 工程根目录（本文件在 configs/ 下，上一级就是根）
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# 预处理输出目录
DATA_DIR = PROJECT_ROOT / "data"
PROCESSED_DIR = DATA_DIR / "processed"      # train/val 的图像与掩膜
SPLIT_DIR = DATA_DIR / "splits"             # train.txt / val.txt / test.txt
PREVIEW_DIR = DATA_DIR / "previews"         # 增强效果预览图

# 后续步骤（先占位，本周按顺序推进）
CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
OTSU_MASK_DIR = OUTPUT_DIR / "otsu_masks"
UNET_MASK_DIR = OUTPUT_DIR / "unet_masks"

# ============================================================
# 2. 预处理超参
# ============================================================
IMG_SIZE = 256                 # 统一缩放尺寸（正方形），U-Net 输入
VAL_RATIO = 0.20               # 从官方 Training 集中再切出的验证比例
RANDOM_SEED = 42               # 全局随机种子，固定划分与增强

# 是否把原图也完整拷贝到 data/processed（占空间约 1.5G）
# False：processed 里只存 256x256 的 npz/jpg 小图，节省空间
COPY_RESIZED_IMAGES = True

# ============================================================
# 3. 基础增强参数（训练集）
# ============================================================
AUG_CFG = {
    "hflip_p": 0.5,            # 水平翻转
    "vflip_p": 0.5,            # 垂直翻转
    "rotate_limit": 30,        # 随机旋转 ±30 度
    "scale_limit": 0.15,       # 随机缩放 ±15%
    "brightness_limit": 0.20,  # 亮度扰动
    "contrast_limit": 0.20,    # 对比度扰动
    "hue_shift_limit": 10,     # 色相扰动（皮肤病变颜色差异大，轻微调）
    "sat_shift_limit": 15,     # 饱和度扰动
    "gauss_noise_p": 0.3,      # 高斯噪声概率
    "gauss_noise_std": 8.0,    # 高斯噪声标准差（0-255 尺度）
    "num_preview": 6,          # 预览图展示的样本数
}


def ensure_dirs():
    """创建所有输出目录（幂等）。"""
    for d in [DATA_DIR, PROCESSED_DIR, SPLIT_DIR, PREVIEW_DIR,
              CHECKPOINT_DIR, OUTPUT_DIR, OTSU_MASK_DIR, UNET_MASK_DIR]:
        d.mkdir(parents=True, exist_ok=True)


if __name__ == "__main__":
    print("PROJECT_ROOT =", PROJECT_ROOT)
    for k, v in RAW_DIRS.items():
        print(f"{k:11s} exists={v.exists()}  {v}")
