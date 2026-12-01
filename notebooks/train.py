"""基于 ResNet18 的垃圾六分类训练脚本。

数据说明（重要）：
    data/train 为完整数据集 2527 张（cardboard 403 / glass 501 / metal 410 /
    paper 594 / plastic 482 / trash 137）。
    原始 data/test 的 390 张经校验与 data/train 逐字节重复（390/390），属于样本泄漏，
    因此不再使用；训练 / 验证 / 测试三份全部由 data/train 分层切分得到。

主要改动：
1. 固定随机种子（python / numpy / torch / DataLoader），同一台机器重复运行结果一致；
2. 从 data/train 按类别分层切出 70% / 15% / 15%（train / val / test）；
   模型按验证集挑，测试集只在训练结束后评一次；
3. 训练结束输出混淆矩阵与每类 precision / recall / F1，写入 outputs/；
4. 所有路径基于本文件位置解析，不再依赖启动目录（CWD）。
"""
import random
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, models, transforms
from tqdm import tqdm

# ================= 路径 =================
ROOT = Path(__file__).resolve().parent.parent  # -> AI-Project/
DATA_DIR = ROOT / "data"
OUT_DIR = ROOT / "outputs"
MODEL_PATH = ROOT / "models" / "best_model.pth"
OUT_DIR.mkdir(parents=True, exist_ok=True)  # 保存权重和图表前先确保目录存在

# ================= 配置参数 =================
SEED = 42
BATCH_SIZE = 32
EPOCHS = 15
LEARNING_RATE = 1e-4
VAL_RATIO = 0.15
TEST_RATIO = 0.15
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ================= 固定随机种子 =================
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.use_deterministic_algorithms(True, warn_only=True)

# 1. 数据预处理（验证 / 测试集与训练集同样标准化，但不做随机增强）
train_transforms = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

eval_transforms = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

# 2. 只用 data/train 这一份数据，按类别分层切 train / val / test
#    （data/test 是它的重复副本，已弃用，见文件开头说明）
base_train = datasets.ImageFolder(DATA_DIR / "train")
class_names = base_train.classes

by_class = defaultdict(list)
for idx, (_, label) in enumerate(base_train.samples):
    by_class[label].append(idx)

gen_split = torch.Generator().manual_seed(SEED)
train_idx, val_idx, test_idx = [], [], []
for label in sorted(by_class):
    idxs = by_class[label]
    perm = torch.randperm(len(idxs), generator=gen_split).tolist()
    n_val = max(1, int(round(len(idxs) * VAL_RATIO)))
    n_test = max(1, int(round(len(idxs) * TEST_RATIO)))
    val_idx.extend(idxs[i] for i in perm[:n_val])
    test_idx.extend(idxs[i] for i in perm[n_val:n_val + n_test])
    train_idx.extend(idxs[i] for i in perm[n_val + n_test:])

# 同一份文件列表分别套「训练增强」和「评估变换」，索引才对得上
train_ds_full = datasets.ImageFolder(DATA_DIR / "train", transform=train_transforms)
eval_ds_full = datasets.ImageFolder(DATA_DIR / "train", transform=eval_transforms)
assert len(train_ds_full) == len(base_train), "训练集扫描顺序不一致，请检查 data/train"
assert len(eval_ds_full) == len(base_train), "训练集扫描顺序不一致，请检查 data/train"

train_set = Subset(train_ds_full, train_idx)
val_set = Subset(eval_ds_full, val_idx)
test_set = Subset(eval_ds_full, test_idx)

train_loader = DataLoader(
    train_set, batch_size=BATCH_SIZE, shuffle=True,
    generator=torch.Generator().manual_seed(SEED),
)
val_loader = DataLoader(val_set, batch_size=BATCH_SIZE, shuffle=False)
test_loader = DataLoader(test_set, batch_size=BATCH_SIZE, shuffle=False)


def class_counts(index_list):
    """把索引列表汇总成 'glass=75, metal=62, ...' 便于打印。"""
    counts = defaultdict(int)
    for i in index_list:
        counts[base_train.samples[i][1]] += 1
    return ", ".join(f"{class_names[k]}={v}" for k, v in sorted(counts.items()))


print(f"设备: {DEVICE} | 随机种子: {SEED} | lr: {LEARNING_RATE}")
print(f"类别: {class_names}")
print(f"训练集 {len(train_idx)} 张 | 验证集 {len(val_idx)} 张 | 测试集 {len(test_idx)} 张")
print("验证集每类: " + class_counts(val_idx))
print("测试集每类: " + class_counts(test_idx))

# 3. 预训练模型
model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
model.fc = nn.Linear(model.fc.in_features, len(class_names))
model = model.to(DEVICE)

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)


@torch.no_grad()
def evaluate(loader):
    """返回 (准确率, 真实标签列表, 预测标签列表)。"""
    model.eval()
    correct = total = 0
    y_true, y_pred = [], []
    for inputs, labels in loader:
        inputs, labels = inputs.to(DEVICE), labels.to(DEVICE)
        outputs = model(inputs)
        pred = outputs.argmax(1)
        correct += (pred == labels).sum().item()
        total += labels.size(0)
        y_true.extend(labels.cpu().tolist())
        y_pred.extend(pred.cpu().tolist())
    return correct / total, y_true, y_pred


# 4. 训练循环（用验证集挑模型，测试集不参与选择）
best_val, best_epoch = 0.0, 0
for epoch in range(EPOCHS):
    model.train()
    running_loss = 0.0
    for inputs, labels in tqdm(train_loader, desc=f"Epoch {epoch + 1}/{EPOCHS}"):
        inputs, labels = inputs.to(DEVICE), labels.to(DEVICE)
        optimizer.zero_grad()
        loss = criterion(model(inputs), labels)
        loss.backward()
        optimizer.step()
        running_loss += loss.item()
    scheduler.step()

    val_acc, _, _ = evaluate(val_loader)
    mark = ""
    if val_acc > best_val:
        best_val, best_epoch = val_acc, epoch + 1
        torch.save(model.state_dict(), MODEL_PATH)
        mark = "  -> 已保存最佳权重"
    print(f"Epoch {epoch + 1:2d}/{EPOCHS} | Loss {running_loss / len(train_loader):.4f} "
          f"| Val Acc {val_acc:.4f}{mark}")

# 5. 用验证集选出的权重，在测试集上只评一次
model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
test_acc, y_true, y_pred = evaluate(test_loader)

k = len(class_names)
cm = np.zeros((k, k), dtype=int)
for t, p in zip(y_true, y_pred):
    cm[t, p] += 1

lines = [f"{'class':<12}{'precision':>10}{'recall':>9}{'f1':>7}{'support':>9}"]
f1_scores = []
for i, name in enumerate(class_names):
    tp = cm[i, i]
    col_sum, row_sum = cm[:, i].sum(), cm[i, :].sum()
    precision = tp / col_sum if col_sum else 0.0
    recall = tp / row_sum if row_sum else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    f1_scores.append(f1)
    lines.append(f"{name:<12}{precision:>10.3f}{recall:>9.3f}{f1:>7.3f}{row_sum:>9d}")
macro_f1 = float(np.mean(f1_scores))
lines.append("-" * 47)
lines.append(f"{'macro avg':<12}{'':>10}{'':>9}{macro_f1:>7.3f}{cm.sum():>9d}")
report = "\n".join(lines)

summary = (
    f"seed={SEED}  lr={LEARNING_RATE}  batch={BATCH_SIZE}  epochs={EPOCHS}  "
    f"val_ratio={VAL_RATIO}  test_ratio={TEST_RATIO}\n"
    f"split from data/train (data/test 因与训练集重复已弃用)\n"
    f"train={len(train_idx)}  val={len(val_idx)}  test={len(test_idx)}\n"
    f"best_epoch={best_epoch}  best_val_acc={best_val:.4f}  test_acc={test_acc:.4f}  macro_f1={macro_f1:.4f}\n\n"
    f"{report}\n"
)
(OUT_DIR / "metrics.txt").write_text(summary, encoding="utf-8")

fig, ax = plt.subplots(figsize=(6.2, 5.2))
im = ax.imshow(cm, cmap="Blues")
ax.set_xticks(range(k), labels=class_names, rotation=45, ha="right")
ax.set_yticks(range(k), labels=class_names)
ax.set_xlabel("Predicted")
ax.set_ylabel("True")
ax.set_title(f"Confusion Matrix (test acc={test_acc:.4f})")
for i in range(k):
    for j in range(k):
        ax.text(j, i, int(cm[i, j]), ha="center", va="center", fontsize=9,
                color="white" if cm[i, j] > cm.max() / 2 else "black")
fig.colorbar(im, ax=ax, fraction=0.046)
fig.tight_layout()
fig.savefig(OUT_DIR / "confusion_matrix.png", dpi=150)
plt.close(fig)

print("\n" + "=" * 56)
print(f"最佳验证集准确率: {best_val:.4f}（第 {best_epoch} 轮）")
print(f"最终测试集准确率: {test_acc:.4f}   <- 写进 README 用这个")
print(f"macro F1        : {macro_f1:.4f}")
print("=" * 56)
print(report)
print(f"\n结果已保存: {OUT_DIR / 'metrics.txt'}")
print(f"           {OUT_DIR / 'confusion_matrix.png'}")
print("训练完成！")
