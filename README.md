# 基于 CNN 的智能垃圾分类系统

## 1. 项目简介

面向日常垃圾分类场景：用户上传一张垃圾照片，系统判断它属于 cardboard（纸板）、glass（玻璃）、metal（金属）、paper（纸张）、plastic（塑料）、trash（其他垃圾）六类中的哪一类，并给出置信度，辅助投放决策。

## 2. 主要功能

- **图片上传识别**：支持 jpg / jpeg / png，单张图片实时推理
- **六分类输出**：返回预测类别与置信度
- **可复现的训练流程**：固定随机种子、按类别分层划分数据、自动保存最佳权重、输出混淆矩阵与每类指标
- **Web 交互界面**：基于 Streamlit，本地一键启动

## 3. 技术方案

- **数据集**：Garbage Classification（TrashNet 六分类，共 2527 张）
- **模型**：ResNet18（ImageNet 预训练 + 微调，替换最后一层全连接为 6 类输出）
- **开发框架**：PyTorch + torchvision；界面 Streamlit；图表 matplotlib
- **应用形式**：本地 Web 应用（`streamlit run`）

**数据划分与训练配置**

| 项目 | 设置 |
|---|---|
| 数据划分 | 剔除 6 张跨类别重复图后，按类别分层切分 70% / 15% / 15% |
| 训练 / 验证 / 测试 | 1765 / 378 / 378 |
| 优化器 | Adam，lr = 1e-4，batch = 32 |
| 训练轮数 | 15 轮，CosineAnnealingLR 调度 |
| 模型选择 | 按验证集准确率保存最佳权重（第 10 轮） |
| 可复现性 | SEED = 42，开启 torch 确定性算法 |

**实验结果**

| 指标 | 数值 |
|---|---|
| 验证集准确率（最佳轮） | 92.86% |
| **测试集准确率（最终）** | **89.95%（340 / 378）** |
| macro F1 | 0.883 |

| 类别 | precision | recall | F1 | 测试样本数 |
|---|---|---|---|---|
| cardboard | 0.948 | 0.917 | 0.932 | 60 |
| glass | 0.873 | 0.920 | 0.896 | 75 |
| metal | 0.885 | 0.885 | 0.885 | 61 |
| paper | 0.942 | 0.910 | 0.926 | 89 |
| plastic | 0.890 | 0.903 | 0.897 | 72 |
| trash | 0.762 | 0.762 | 0.762 | 21 |

> 测试集仅用于最终评估一次，不参与任何调参或模型选择；表中数字为单次固定种子的结果，重复运行可完全复现。

**已知限制**

1. **glass 与 plastic 混淆最多**（测试集互混 8 次），两者均为透明材质、视觉特征接近；metal 与 glass 之间也有 5 次误判。
2. **trash 类样本最少**（训练 95 张、验证 21 张、测试 21 张），F1 仅 0.762，是主要短板。
3. 原数据集附带的 test 划分与本项目训练集存在**逐字节重复**（390/390），构成样本泄漏，已弃用并在代码中重新分层划分，详见 `notebooks/train.py` 文件头注释。

## 4. 项目结构

```text
AI-Project/
├── README.md                 # 项目说明
├── requirements.txt          # 依赖清单（已锁定版本）
├── app/
│   └── app.py                # Streamlit 应用入口
├── models/
│   └── best_model.pth        # 最佳权重，从 Release 下载（见第 7 节，不随仓库提交）
├── notebooks/
│   └── train.py              # 训练脚本（含分层划分、评估、混淆矩阵输出）
├── data/
│   ├── train/                # 数据集目录，按类分子文件夹（不上传仓库）
│   └── _removed_duplicates/  # 排查数据泄漏时移除的 6 张跨类重复图（仅备查）
├── outputs/
│   ├── metrics.txt           # 训练与测试指标
│   └── confusion_matrix.png  # 混淆矩阵
├── docs/
│   └── app_demo.png          # 应用界面截图
└── demo/                     # 演示视频或在线体验链接（可选）
```

## 5. 环境配置

- **Python 版本**：3.14.3（64-bit）
- **PyTorch**：2.15.0+cpu，torchvision 0.29.2
- **其他主要依赖**：streamlit 1.67.0、numpy 2.5.5、pandas 3.1.1、matplotlib 3.11.2、Pillow 13.0.0、tqdm 4.70.1
- 仅 CPU 即可运行；若环境有 CUDA，脚本会自动选择 GPU

安装依赖：

```bash
pip install -r requirements.txt
```

## 6. 数据集准备

- **来源**：[Garbage Classification (Kaggle)](https://www.kaggle.com/datasets/asdasdasasdas/garbage-classification)，为 TrashNet 六分类数据
- **目录组织**：下载后按类别放入 `data/train/<类别名>/`，类别名需为
  `cardboard`、`glass`、`metal`、`paper`、`plastic`、`trash`
- **规模**：cardboard 403、glass 498、metal 409、paper 594、plastic 480、trash 137，共 2521 张
  （原始 2527 张，移除 3 对跨类别重复图共 6 张后为 2521 张）
- **预处理**：训练时统一 `Resize(224, 224)` + ImageNet 归一化；训练集额外使用随机水平翻转与 ±10° 旋转，验证/测试集不做随机增强
- 数据集体积较大，**不随仓库上传**，请按上述方式自行下载放置

## 7. 运行方法

```bash
# 1) 安装依赖
pip install -r requirements.txt

# 2) 下载预训练权重（42.7 MB），放到 models/ 目录
#    https://github.com/L061124/AI-Project-Task/releases/download/v1.0/best_model.pth
#    已有权重可跳过第 3 步；没有权重也可直接训练生成

# 3) 训练（可选，CPU 约 16 分钟，会覆盖 models/best_model.pth）
python notebooks/train.py

# 4) 启动 Web 应用（在项目根目录执行）
streamlit run app/app.py
```

预训练权重下载地址（GitHub Release v1.0）：
<https://github.com/L061124/AI-Project-Task/releases/download/v1.0/best_model.pth>

下载后应位于 `models/best_model.pth`（约 42.7 MB，对应测试集准确率 89.95%）。
训练完成后会在 `models/` 生成 `best_model.pth`，在 `outputs/` 生成 `metrics.txt` 与 `confusion_matrix.png`。
脚本使用基于文件位置的绝对路径，从任意目录执行均可正常运行。

## 8. 效果展示

**应用界面**（上传图片后点击「开始识别」，返回类别与置信度）：

![应用界面](docs/app_demo.png)

点击查看原图：[docs/app_demo.png](docs/app_demo.png)

**测试集混淆矩阵**（378 张测试样本，准确率 89.95%）：

![混淆矩阵](outputs/confusion_matrix.png)

## 9. 项目成员与分工

| 成员 | 负责内容 |
|---|---|
| 李杰庆 | 数据整理与泄漏排查（发现原 test 与 train 390 张重复，剔除 6 张跨类重复图并按类别分层划分 70/15/15）、ResNet18 微调与训练流程改造（固定种子、调整学习率与调度器、按验证集选模型）、评估与误差分析（混淆矩阵、每类 P/R/F1）、Streamlit 应用开发、文档与仓库整理 |
| 周福 | |
| 周艺博 | |

## 10. 参考来源与致谢

- 数据集：Garbage Classification，Kaggle，<https://www.kaggle.com/datasets/asdasdasasdas/garbage-classification>
- 原始数据：TrashNet，Gary Thung & Mindy Yang, *Classification of Trash for Recyclability Status*, Stanford CS229 Project Report, 2016
- 预训练模型：ResNet18 ImageNet 权重，`torchvision.models.ResNet18_Weights.IMAGENET1K_V1`
- 框架：PyTorch <https://pytorch.org/>、Streamlit <https://streamlit.io/>
- 本组工作：数据泄漏排查与重新划分、训练流程改造（固定种子 / 分层划分 / 按验证集选模型）、评估指标与混淆矩阵输出、Web 应用实现
