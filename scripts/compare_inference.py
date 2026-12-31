
# ==========================================
# PyTorch 与 ONNX Runtime 推理结果对比
# ==========================================

import torch
import onnxruntime as ort
import numpy as np

from torchvision.models import resnet18, ResNet18_Weights
from PIL import Image


# 1. 加载 PyTorch 模型
weights = ResNet18_Weights.DEFAULT
model = resnet18(weights=weights)
model.eval()


# 2. 读取真实图片
image = Image.open("images/test.jpg").convert("RGB")

# 使用预训练模型对应的预处理方法
preprocess = weights.transforms()
input_tensor = preprocess(image).unsqueeze(0)


# 3. 使用 PyTorch 执行推理
with torch.inference_mode():
    pytorch_output = model(input_tensor)

# 转换为 NumPy 数组，方便后续比较
pytorch_output = pytorch_output.numpy()


# 4. 创建 ONNX Runtime 推理会话
session = ort.InferenceSession(
    "models/onnx/resnet18.onnx",
    providers=["CPUExecutionProvider"]
)

# 获取 ONNX 模型的输入名称
input_name = session.get_inputs()[0].name

# 将 PyTorch Tensor 转换为 NumPy 数组
input_data = input_tensor.numpy()

# 使用 ONNX Runtime 执行推理
onnx_output = session.run(
    None,
    {input_name: input_data}
)[0]


# 5. 比较两个模型的输出
# 计算所有输出元素的最大绝对误差
max_error = np.max(
    np.abs(pytorch_output - onnx_output)
)

# 计算平均绝对误差
mean_error = np.mean(
    np.abs(pytorch_output - onnx_output)
)

print("========== Output Comparison ==========")

print("PyTorch output shape:", pytorch_output.shape)
print("ONNX output shape:", onnx_output.shape)

print("Maximum absolute error:", max_error)
print("Mean absolute error:", mean_error)


# 6. 比较 Top-1 预测类别
pytorch_class = np.argmax(pytorch_output, axis=1)[0]
onnx_class = np.argmax(onnx_output, axis=1)[0]

categories = weights.meta["categories"]

print("\n========== Prediction Comparison ==========")

print("PyTorch prediction:", categories[pytorch_class])
print("ONNX prediction:", categories[onnx_class])

print("Predictions match:", pytorch_class == onnx_class)
