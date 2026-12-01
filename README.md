# 基于深度学习的皮肤病变图像分析系统

ISIC 2018 Task1（皮肤镜图像病灶分析）课程项目 · PyTorch + OpenCV + scikit-image

## 目录结构

```
├── configs/config.py        # 全局配置：路径 / 超参 / 种子（改这里即可）
├── src/
│   ├── pipeline_utils.py    # 公共工具：读写、resize、增强、叠加可视化
│   ├── otsu_lib.py          # Otsu 核心算法 + IoU/Dice（被 02 和 05 复用）
│   ├── dataset.py           # torch Dataset/DataLoader（训练用）
│   ├── 01_preprocess.py     # 第1步：配对、划分、resize、增强、预览
│   ├── 02_otsu_baseline.py  # 第2步：Otsu 传统基线 + 逐张指标
│   ├── 03_train_unet.py     # 第3步：U-Net(R34, ImageNet 预训练) 微调
│   ├── quality_gate.py      # 质量门控：对比度分档 → 可信度 + 预估 IoU
│   ├── lesion_analysis.py   # 病灶形态分析：ABCD 四维描述 + 分级 + 卡片
│   ├── 18_calibrate_lesion.py  # ABCD 分级阈值标定（val 519 三分位）
│   ├── 19_test_lesion.py       # ABCD 一致性效果验证（预测 vs GT 双口径）
│   ├── 20_abcd_classify.py     # ABCD 特征 → 良恶性分类 + 效果评价 + 基线对比
│   ├── lesion_classifier.py    # 良恶性分类推理模块（Demo 调用）
│   ├── 19_test_lesion.py    # ABCD 效果验证（预测 vs GT 双口径一致性）
│   ├── 05_demo_cli.py       # 第4步：终端版 Demo（单张 / 批量，集成+TTA）
│   ├── 06_error_analysis.py # 误差分析：分桶、误差带、失败归因
│   ├── 07_feature_quant.py  # 特征量化 A/B
│   ├── 08_ph2_eval.py       # PH2 跨库零样本评估
│   ├── 09_boundary_fix.py   # 边界修复：推理端多方案对比
│   ├── 10_boundary_finetune.py  # 边界损失（距离图）微调
│   ├── 11_train_512.py      # 512 分辨率重训（实测失败，保留作记录）
│   ├── 12_feature_c.py      # 特征 C：颜色异质度
│   └── 13_external_validation.py  # PH2 专家评分外部效度验证
├── start_demo.bat           # 双击即跑终端 Demo（可把图片拖到图标上）
├── data/
│   ├── splits/              # train/val/test.txt + stats.json（可复现划分）
│   ├── processed/           # 256x256 图像与掩膜
│   └── previews/            # 配对检查图、增强预览图
├── outputs/
│   ├── otsu_masks/          # Otsu 输出掩膜
│   ├── otsu_metrics_val.csv # Otsu 逐张指标（误差分析素材）
│   ├── otsu_summary_val.json / unet_summary.json
│   ├── train_log.csv        # 每个 epoch 的训练记录（周报素材）
│   └── previews/            # otsu_vis / unet_vis 对比图
└── checkpoints/             # unet_best.pth（基线）+ unet_bnd.pth（边界损失，集成成员）
```

## 快速开始

```bash
# 1) 环境（Python 3.13，RTX 50 系显卡需 cu128）
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt

# 2) 按顺序运行（改好 configs/config.py 里的 DATA_ROOT）
python src/01_preprocess.py            # 数据预处理 + 增强
python src/02_otsu_baseline.py         # Otsu 基线（默认 val 集）
python src/03_train_unet.py            # U-Net 微调（默认 15 epoch）

# 3) Demo（终端版）
python src/05_demo_cli.py <图片路径>   # 单张；给目录则批量
# 或直接双击 start_demo.bat（把图片拖到它图标上）
```

## 可复现性

- 全局种子 `RANDOM_SEED=42`（configs/config.py），控制划分与增强
- 划分：训练集按 stem 排序 → 固定种子 shuffle → 前 20% 为 val
- train/val 清单落盘在 `data/splits/*.txt`，重复运行不漂移
- PyTorch 种子在 `03_train_unet.py::set_all_seed` 固定

## 结果（256x256, seed=42, val 集 519 张）

| 方法 | IoU | Dice | HD95 中位 | FPS |
|---|---|---|---|---|
| Otsu | 0.465 | 0.549 | — | ~1069 (CPU) |
| U-Net (R34) | 0.8315 | 0.9002 | 7.00 | 223.7 (GPU) |
| U-Net 集成×2 + TTA5 | 0.8382 | 0.9051 | 6.59 | ~21 |

## 数据

- ISIC 2018 Task1: Training 2594 对（官方），内部切分为 train 2075 / val 519
- 官方 Validation 100 对作为独立 test 集（demo 演示用，不参与训练）
- 数据卡片（来源/许可/偏差）：待补

## 已知问题与后续（按开题报告路线）

- Otsu 对浅色病变完全失效（见 outputs/previews/otsu_vis_val.png 前两行）——误差分析素材
- 后续：PH2 跨数据集测试、特征量化（老师要求加分项）、热力图、K-means 基线
