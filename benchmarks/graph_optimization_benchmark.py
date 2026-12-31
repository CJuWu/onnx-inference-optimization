
# ==========================================
# ONNX Runtime 不同计算图优化等级的性能对比
# ==========================================

import time
import numpy as np
import onnxruntime as ort

from PIL import Image
from torchvision.models import ResNet18_Weights


# 1. 读取真实图片并进行预处理
weights = ResNet18_Weights.DEFAULT

image = Image.open("images/test.jpg").convert("RGB")

input_data = weights.transforms()(image).unsqueeze(0).numpy()


# 2. 定义不同图优化等级
optimization_levels = {
    "DISABLE_ALL": ort.GraphOptimizationLevel.ORT_DISABLE_ALL,
    "BASIC": ort.GraphOptimizationLevel.ORT_ENABLE_BASIC,
    "EXTENDED": ort.GraphOptimizationLevel.ORT_ENABLE_EXTENDED,
    "ALL": ort.GraphOptimizationLevel.ORT_ENABLE_ALL
}


# 3. 定义 Benchmark 函数
def benchmark(session, input_data, warmup=20, runs=100):

    input_name = session.get_inputs()[0].name

    # 预热
    for _ in range(warmup):
        session.run(None, {input_name: input_data})

    times = []

    # 正式测量
    for _ in range(runs):

        start = time.perf_counter()

        session.run(None, {input_name: input_data})

        end = time.perf_counter()

        times.append((end - start) * 1000)

    times = np.array(times)

    return {
        "mean": np.mean(times),
        "p50": np.percentile(times, 50),
        "p95": np.percentile(times, 95)
    }


# 4. 逐个测试优化等级
results = []

for name, level in optimization_levels.items():

    print(f"\nTesting optimization: {name}")

    options = ort.SessionOptions()

    # 设置计算图优化等级
    options.graph_optimization_level = level

    # 固定线程数为8，便于控制实验变量
    options.intra_op_num_threads = 8

    # 创建推理会话
    session = ort.InferenceSession(
        "models/onnx/resnet18.onnx",
        sess_options=options,
        providers=["CPUExecutionProvider"]
    )

    # 执行测试
    result = benchmark(session, input_data)

    results.append({
        "optimization": name,
        **result
    })


# 5. 输出结果
print("\n========== Graph Optimization Results ==========")

for result in results:

    print(
        f"{result['optimization']:12s} | "
        f"Mean: {result['mean']:.3f} ms | "
        f"P50: {result['p50']:.3f} ms | "
        f"P95: {result['p95']:.3f} ms"
    )
