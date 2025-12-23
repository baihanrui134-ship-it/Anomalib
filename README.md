# Anomalib 异常检测项目

## 项目简介

本项目基于 [Anomalib](https://github.com/openvinotoolkit/anomalib) 深度学习库，实现了一个完整的图像异常检测系统。项目使用 Patchcore 模型进行工业场景下的缺陷检测，支持模型训练、推理预测、结果可视化等功能。

## 项目结构

```
anomalib/
├── src/                          # 源代码目录
│   ├── train.py                  # 模型训练脚本
│   ├── predict.py                # 模型预测脚本
│   ├── analyze_threshold.py      # 阈值分析工具
│   ├── augmentations/            # 数据增强模块
│   │   ├── augmentation_train.py # 训练时数据增强
│   │   └── augmentation_eval.py  # 评估时数据增强
│   └── tools/                    # 工具函数
│       ├── visualize_heatmap.py  # 热力图可视化
│       ├── roi.py                # ROI 相关工具
│       ├── transform_photos.py   # 图像转换工具
│       └── show_and_print_xy.py  # 坐标显示工具
├── datasets/                     # 数据集目录
│   ├── a_dataset/               # 数据集 A
│   │   ├── good/                # 正常样本
│   │   ├── defect/              # 缺陷样本
│   │   ├── predict/             # 待预测图像
│   │   └── predict_results/     # 预测结果
│   ├── b_dataset/               # 数据集 B
│   └── c_dataset/               # 数据集 C
├── a_datasets_results/          # 数据集 A 的训练结果
├── b_datasets_results/          # 数据集 B 的训练结果
└── train.py                     # 根目录训练脚本（简化版）
```

## 核心功能

### 1. 模型训练 (`src/train.py`)

训练脚本使用 Patchcore 模型进行异常检测训练，支持自定义数据增强策略。

**主要特性：**
- 使用 GPU 加速训练
- 自定义训练和评估时的数据增强
- 支持批量大小和工作线程数配置
- 自动保存模型检查点和训练结果

**使用示例：**
```python
python -m src.train
```

**配置说明：**
- `train_batch_size`: 训练批次大小（默认：4）
- `eval_batch_size`: 评估批次大小（默认：4）
- `num_workers`: 数据加载线程数（默认：2）
- `brightness_jitter`: 亮度扰动幅度（默认：0.05）
- `accelerator`: 加速器类型（"gpu" 或 "cpu"）
- `devices`: GPU 设备数量（默认：1）

### 2. 模型预测 (`src/predict.py`)

对单张图像或图像文件夹进行异常检测预测，并生成可视化结果。

**主要特性：**
- 批量预测支持
- 自动生成异常热力图
- 结果可视化（原图 + 热力图叠加）
- 自动保存预测结果

**使用示例：**
```python
python -m src.predict
```

**输出说明：**
- 预测结果保存在 `datasets/{dataset_name}/predict_results/` 目录
- 文件名格式：`{原文件名}_{标签}_{分数}.jpg`
- 标签：`OK`（正常）或 `NG`（异常）
- 分数：异常得分（0-1 之间，越高越异常）

### 3. 数据增强模块

#### 训练时增强 (`src/augmentations/augmentation_train.py`)

**增强策略：**
- 随机旋转：小角度倾斜（±3度）
- 亮度扰动：小幅亮度变化（±5%）
- 标准化：归一化到指定均值和标准差

**参数配置：**
- `brightness_jitter`: 亮度扰动幅度（默认：0.05）
- `rotate_degree`: 旋转角度范围（默认：3.0）
- `mean`: 标准化均值（默认：(0.5, 0.5, 0.5)）
- `std`: 标准化标准差（默认：(0.5, 0.5, 0.5)）

#### 评估时增强 (`src/augmentations/augmentation_eval.py`)

**增强策略：**
- 仅进行标准化处理
- 保持图像原始特征，不进行随机变换

### 4. 阈值分析工具 (`src/analyze_threshold.py`)

分析正常样本和缺陷样本的异常得分分布，帮助确定最优检测阈值。

**功能：**
- 统计正常样本和缺陷样本的得分分布
- 计算得分的最小值、最大值、均值和标准差
- 推荐候选阈值：
  - 中间阈值：正常样本最大值和缺陷样本最小值的中间值
  - 99% 分位数阈值：正常样本的 99% 分位数

**使用示例：**
```python
python -m src.analyze_threshold
```

### 5. 可视化工具 (`src/tools/visualize_heatmap.py`)

生成异常检测结果的可视化图像，包括原图和热力图叠加。

**功能：**
- 生成异常热力图（使用 JET 色彩映射）
- 原图与热力图叠加显示
- 在图像上标注预测标签和得分
- 自动保存可视化结果

## 数据集格式

项目支持文件夹格式的数据集，目录结构如下：

```
datasets/
└── {dataset_name}/
    ├── good/          # 正常样本（训练用）
    ├── defect/        # 缺陷样本（可选，用于测试）
    ├── predict/       # 待预测图像
    └── predict_results/  # 预测结果输出目录
```

**注意事项：**
- `good/` 目录必须包含正常样本用于训练
- `defect/` 目录可选，用于模型测试和阈值分析
- 支持的图像格式：`.jpg`, `.jpeg`, `.png` 等

## 环境要求

### 硬件要求

#### 最低配置
- **CPU**: 4 核心处理器（Intel i5 或同等性能）
- **内存**: 8 GB RAM
- **存储**: 至少 10 GB 可用空间（用于安装依赖和存储模型）
- **GPU**: 可选，但推荐使用（训练速度会显著提升）

#### 推荐配置
- **CPU**: 8 核心或更多（Intel i7/i9 或 AMD Ryzen 7/9）
- **内存**: 16 GB RAM 或更多
- **存储**: 50 GB+ 可用空间（SSD 推荐，用于快速数据加载）
- **GPU**: 
  - NVIDIA GPU（推荐）
  - 显存：至少 4 GB（GTX 1050 Ti 或更高）
  - **推荐：8 GB+ 显存（RTX 3060, RTX 2060 Super 或更高）** - 更稳定可靠
  - 支持 CUDA 11.8+ 或 12.1+
  - 计算能力：6.0 或更高（Pascal 架构及以上）

#### GPU 训练配置
- **显存要求**：
  - 批次大小 4：至少 4 GB 显存（最低要求）
  - 批次大小 8：至少 6 GB 显存，**推荐 8 GB+ 更稳定**
  - 批次大小 16：至少 8 GB 显存，**推荐 10 GB+ 更稳定**
  - **建议：8 GB 以上显存可确保训练过程稳定，避免 OOM（内存溢出）错误**
- **多 GPU 支持**：支持多 GPU 训练（需要修改 `devices` 参数）

#### CPU 训练说明
- 项目支持 CPU 训练，但速度较慢
- CPU 训练适合：
  - 小规模数据集测试
  - 模型推理
  - 无 GPU 环境
- 预计训练时间：CPU 训练时间约为 GPU 的 10-20 倍

#### 存储建议
- **数据集存储**：建议使用 SSD，提升数据加载速度
- **模型检查点**：每个模型约占用 100-500 MB
- **训练结果**：包含图像和日志，每个实验约 100 MB - 2 GB

### Python 版本
- Python 3.8+

### 主要依赖
- `anomalib`: 异常检测库
- `torch`: PyTorch 深度学习框架
- `torchvision`: 图像处理库
- `opencv-python`: 图像处理
- `matplotlib`: 可视化
- `numpy`: 数值计算

### 安装步骤

1. 创建虚拟环境（推荐）：
```bash
python -m venv venv
```

2. 激活虚拟环境：
```bash
# Windows
venv\Scripts\activate

# Linux/Mac
source venv/bin/activate
```

3. 安装依赖：
```bash
pip install anomalib torch torchvision opencv-python matplotlib numpy
```

## 使用流程

### 1. 准备数据集

将数据集按照上述格式放置在 `datasets/` 目录下。

### 2. 训练模型

修改 `src/train.py` 中的数据集路径和配置参数，然后运行：

```bash
python -m src.train
```

训练完成后，模型检查点会保存在 `{dataset_name}_results/Patchcore/{dataset_name}/latest/weights/lightning/model.ckpt`

### 3. 分析阈值（可选）

运行阈值分析工具，确定合适的检测阈值：

```bash
python -m src.analyze_threshold
```

### 4. 进行预测

修改 `src/predict.py` 中的：
- 预测图像路径
- 模型检查点路径
- 检测阈值（`THRESHOLD` 变量）

然后运行：

```bash
python -m src.predict
```

### 5. 查看结果

预测结果保存在 `datasets/{dataset_name}/predict_results/` 目录，包含：
- 原图
- 异常热力图叠加
- 预测标签和得分标注

## 模型说明

### Patchcore 模型

Patchcore 是一种基于内存库的异常检测方法，具有以下特点：

- **无需异常样本训练**：仅使用正常样本进行训练
- **高效推理**：使用核心集（coreset）减少内存占用
- **像素级定位**：能够定位异常区域
- **工业应用友好**：适合工业缺陷检测场景

### 模型参数

- **输入尺寸**：256×256 像素
- **特征提取器**：预训练的 Wide ResNet-50
- **核心集大小**：自动优化

## 配置说明

### 训练配置

在 `src/train.py` 中可以调整以下参数：

```python
datamodule = Folder(
    name="a_dataset",                    # 数据集名称
    root="./datasets/a_dataset",          # 数据集根目录
    normal_dir="good",                    # 正常样本目录
    abnormal_dir="defect",                # 异常样本目录
    train_batch_size=4,                  # 训练批次大小
    eval_batch_size=4,                   # 评估批次大小
    num_workers=2,                        # 数据加载线程数
    train_augmentations=train_aug,        # 训练时增强
    val_augmentations=eval_aug,           # 验证时增强
    test_augmentations=eval_aug,          # 测试时增强
)
```

### 预测配置

在 `src/predict.py` 中可以调整以下参数：

```python
THRESHOLD = 0.45  # 异常检测阈值，根据阈值分析结果调整
```

## 常见问题

### 1. GPU 内存不足

- 减小 `train_batch_size` 和 `eval_batch_size`
- 使用 `accelerator="cpu"` 进行 CPU 训练（速度较慢）

### 2. 检测效果不佳

- 检查数据集质量，确保正常样本具有代表性
- 调整数据增强参数
- 尝试不同的检测阈值
- 增加训练数据量

### 3. 预测结果不准确

- 运行阈值分析工具，重新确定检测阈值
- 检查预测图像的预处理是否与训练时一致
- 确保模型检查点路径正确

## 项目特点

1. **模块化设计**：代码结构清晰，易于扩展和维护
2. **自定义增强**：针对工业场景优化的数据增强策略
3. **完整流程**：从训练到预测的完整工作流
4. **可视化支持**：直观的结果展示和热力图可视化
5. **工具丰富**：提供阈值分析等实用工具

## 未来改进方向

- [ ] 支持更多异常检测模型（Padim, Fastflow 等）
- [ ] 添加模型性能评估指标（AUC, F1-score 等）
- [ ] 支持批量阈值优化
- [ ] 添加模型导出功能（ONNX, OpenVINO 等）
- [ ] 支持视频异常检测
- [ ] 添加 Web 界面

## 参考资料

- [Anomalib 官方文档](https://anomalib.readthedocs.io/)
- [Patchcore 论文](https://arxiv.org/abs/2106.08265)
- [PyTorch Lightning 文档](https://lightning.ai/docs/pytorch/)

## 许可证

本项目基于 Anomalib 库开发，请遵循相应的开源许可证。

## 联系方式

如有问题或建议，请提交 Issue 或联系项目维护者。

