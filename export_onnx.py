
# ==========================================
# 将 PyTorch ResNet18 导出为 ONNX 模型
# ==========================================

import torch
import os

from torchvision.models import resnet18, ResNet18_Weights


# 第一步：加载预训练模型
weights = ResNet18_Weights.DEFAULT
model = resnet18(weights=weights)

# 切换到推理模式
model.eval()


# 第二步：创建一个模拟输入
# 输入形状：[Batch Size, Channel, Height, Width]
dummy_input = torch.randn(1, 3, 224, 224)


# 第三步：创建模型保存目录
os.makedirs("models/onnx", exist_ok=True)


# 第四步：定义 ONNX 模型保存路径
onnx_path = "models/onnx/resnet18.onnx"


# 第五步：执行模型导出
torch.onnx.export(
    model,
    dummy_input,
    onnx_path,

    # 指定输入和输出的名称
    input_names=["input"],
    output_names=["output"],

    # 允许 Batch Size 动态变化
    dynamic_axes={
        "input": {0: "batch_size"},
        "output": {0: "batch_size"}
    },

    # 指定 ONNX 算子集版本
    opset_version=17,

    # 使用传统导出路径，便于当前入门实验理解
    dynamo=False
)

print("ONNX export successful!")
print("Saved to:", onnx_path)
