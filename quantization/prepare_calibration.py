
# ==========================================
# 准备 ResNet18 静态量化校准数据
# ==========================================

import os
import torch

from torchvision import datasets
from torchvision.models import ResNet18_Weights


# 1. 设置数据集保存路径
data_root = "calibration_data"

os.makedirs(data_root, exist_ok=True)


# 2. 获取 ResNet18 对应的预处理方式
weights = ResNet18_Weights.DEFAULT
preprocess = weights.transforms()


# 3. 下载 CIFAR-10 训练集
# 注意：这里仅用于初步熟悉校准流程，
# 不代表它是最佳的 ImageNet 校准数据集。
dataset = datasets.CIFAR10(
    root=data_root,
    train=True,
    download=True,
    transform=preprocess
)


# 4. 检查数据集
print("Dataset size:", len(dataset))

# 查看第一张图片的 Tensor 形状
image, label = dataset[0]

print("Input shape:", image.shape)
print("Label:", label)


# 5. 检查数据格式
assert image.shape == (3, 224, 224)

print("Calibration data preparation successful!")
