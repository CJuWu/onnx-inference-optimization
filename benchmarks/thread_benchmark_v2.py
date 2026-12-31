
# ==========================================
# ONNX Runtime CPU 多线程重复实验
# ==========================================

import time
import random
import numpy as np
import onnxruntime as ort

from PIL import Image
from torchvision.models import ResNet18_Weights


# 1. 读取测试图片并进行预处理
weights = ResNet18_Weights.DEFAULT

image = Image.open("images/test.jpg").convert("RGB")
input_data = weights.transforms()(image).unsqueeze(0).numpy()


# 2. 定义测试配置
thread_counts = [1, 2, 4, 8, 16]

# 每个配置重复5轮
repeat_times = 5

# 每轮正式测量100次
runs = 100

# 保存所有实验结果
all_results = []


# 3. 构造随机测试顺序
# 避免每次都按照1、2、4、8、16的顺序测试
test_order = []

for repeat_id in range(repeat_times):

    current_order = thread_counts.copy()

    random.shuffle(current_order)

    for threads in current_order:
        test_order.append((repeat_id + 1, threads))


# 4. 执行测试
for repeat_id, num_threads in test_order:

    print(
        f"\nRound {repeat_id}, "
        f"Threads = {num_threads}"
    )

    # 创建 ONNX Runtime 配置
    options = ort.SessionOptions()

    # 设置算子内部线程数
    options.intra_op_num_threads = num_threads

    # 创建推理会话
    session = ort.InferenceSession(
        "models/onnx/resnet18.onnx",
        sess_options=options,
        providers=["CPUExecutionProvider"]
    )

    input_name = session.get_inputs()[0].name

    # 预热20次
    for _ in range(20):
        session.run(None, {input_name: input_data})

    # 正式测量
    times = []

    for _ in range(runs):

        start = time.perf_counter()

        session.run(None, {input_name: input_data})

        end = time.perf_counter()

        times.append((end - start) * 1000)

    # 保存本轮统计结果
    result = {
        "round": repeat_id,
        "threads": num_threads,
        "mean": np.mean(times),
        "p50": np.percentile(times, 50),
        "p95": np.percentile(times, 95)
    }

    all_results.append(result)

    print(
        f"Mean: {result['mean']:.3f} ms, "
        f"P95: {result['p95']:.3f} ms"
    )


# 5. 汇总5轮实验结果
print("\n========== Final Summary ==========")

for threads in thread_counts:

    current_results = [
        item for item in all_results
        if item["threads"] == threads
    ]

    means = [item["mean"] for item in current_results]

    print(
        f"Threads: {threads:2d} | "
        f"Mean of rounds: {np.mean(means):.3f} ms | "
        f"Std: {np.std(means):.3f} ms"
    )
