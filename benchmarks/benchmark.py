
# ==========================================
# PyTorch 与 ONNX Runtime 推理性能 Benchmark
# ==========================================

import time
import numpy as np
import torch
import onnxruntime as ort

from torchvision.models import resnet18, ResNet18_Weights
from PIL import Image


# 1. 加载 PyTorch 模型
weights = ResNet18_Weights.DEFAULT
model = resnet18(weights=weights)
model.eval()


# 2. 读取并预处理真实图片
image = Image.open("images/test.jpg").convert("RGB")
preprocess = weights.transforms()

# 转换成 Tensor，并增加 Batch 维度
input_tensor = preprocess(image).unsqueeze(0)


# 3. 加载 ONNX Runtime 模型
session_options = ort.SessionOptions()

# 暂时使用默认线程设置
session = ort.InferenceSession(
    "models/onnx/resnet18.onnx",
    sess_options=session_options,
    providers=["CPUExecutionProvider"]
)

input_name = session.get_inputs()[0].name

# ONNX Runtime 接收 NumPy 数组
input_data = input_tensor.numpy()


# 4. 定义 PyTorch 推理函数
def pytorch_inference():

    with torch.inference_mode():
        return model(input_tensor)


# 5. 定义 ONNX Runtime 推理函数
def onnx_inference():

    return session.run(
        None,
        {input_name: input_data}
    )[0]


# 6. 定义通用 Benchmark 函数
def benchmark(func, warmup=20, runs=100):

    # 预热：让计算过程进入相对稳定的状态
    for _ in range(warmup):
        func()

    # 记录每次推理的耗时
    times = []

    for _ in range(runs):

        start = time.perf_counter()

        func()

        end = time.perf_counter()

        # 将秒转换为毫秒
        elapsed_ms = (end - start) * 1000

        times.append(elapsed_ms)

    times = np.array(times)

    # 计算统计指标
    return {
        "mean": np.mean(times),
        "p50": np.percentile(times, 50),
        "p95": np.percentile(times, 95),
        "min": np.min(times),
        "max": np.max(times)
    }


# 7. 执行性能测试
print("Benchmarking PyTorch...")
pytorch_results = benchmark(pytorch_inference)

print("Benchmarking ONNX Runtime...")
onnx_results = benchmark(onnx_inference)


# 8. 打印实验结果
print("\n========== Benchmark Results ==========")

print("\nPyTorch:")
for key, value in pytorch_results.items():
    print(f"{key}: {value:.3f} ms")

print("\nONNX Runtime:")
for key, value in onnx_results.items():
    print(f"{key}: {value:.3f} ms")


# 9. 计算相对速度
speedup = (
    pytorch_results["mean"] /
    onnx_results["mean"]
)

print("\nRelative speedup (PyTorch / ONNX):")
print(f"{speedup:.3f}x")
