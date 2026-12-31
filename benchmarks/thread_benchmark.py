
# ==========================================
# ONNX Runtime CPU 线程数性能实验
# ==========================================

import time
import numpy as np
import onnxruntime as ort

from PIL import Image
from torchvision.models import ResNet18_Weights


# 1. 读取真实图片
# 使用 ResNet18 对应的预处理方式
weights = ResNet18_Weights.DEFAULT

image = Image.open("images/test.jpg").convert("RGB")

preprocess = weights.transforms()

# 转换成 NumPy 数组，供 ONNX Runtime 使用
input_tensor = preprocess(image).unsqueeze(0)
input_data = input_tensor.numpy()


# 2. 定义 Benchmark 函数
def benchmark(session, input_data, warmup=20, runs=100):

    # 获取 ONNX 模型输入名称
    input_name = session.get_inputs()[0].name

    # 预热
    for _ in range(warmup):
        session.run(None, {input_name: input_data})

    # 正式计时
    times = []

    for _ in range(runs):

        start = time.perf_counter()

        session.run(None, {input_name: input_data})

        end = time.perf_counter()

        elapsed_ms = (end - start) * 1000

        times.append(elapsed_ms)

    times = np.array(times)

    return {
        "mean": np.mean(times),
        "p50": np.percentile(times, 50),
        "p95": np.percentile(times, 95)
    }


# 3. 测试不同线程数
thread_counts = [1, 2, 4, 8, 16]

results = []

for num_threads in thread_counts:

    print(f"\nTesting threads = {num_threads}")

    # 创建 Session 配置
    options = ort.SessionOptions()

    # 设置算子内部线程数
    options.intra_op_num_threads = num_threads

    # 创建推理会话
    session = ort.InferenceSession(
        "models/onnx/resnet18.onnx",
        sess_options=options,
        providers=["CPUExecutionProvider"]
    )

    # 执行性能测试
    result = benchmark(session, input_data)

    results.append({
        "threads": num_threads,
        **result
    })


# 4. 输出结果
print("\n========== Thread Benchmark ==========")

for result in results:

    print(
        f"Threads: {result['threads']:2d} | "
        f"Mean: {result['mean']:.3f} ms | "
        f"P50: {result['p50']:.3f} ms | "
        f"P95: {result['p95']:.3f} ms"
    )


# 5. 找出平均延迟最低的线程数
best = min(results, key=lambda x: x["mean"])

print("\nBest thread count:", best["threads"])
print("Best mean latency:", f"{best['mean']:.3f} ms")
