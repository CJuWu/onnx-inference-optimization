# 导入项目所需的核心库
import torch
import torchvision
import onnx
import onnxruntime as ort
import numpy as np

# 打印各个库的版本
print("PyTorch:", torch.__version__)
print("Torchvision:", torchvision.__version__)
print("ONNX:", onnx.__version__)
print("ONNX Runtime:", ort.__version__)
print("NumPy:", np.__version__)

# 查看 PyTorch 是否可以使用 CUDA
print("CUDA available:", torch.cuda.is_available())

# 查看 ONNX Runtime 支持的执行设备
print("ORT providers:", ort.get_available_providers())