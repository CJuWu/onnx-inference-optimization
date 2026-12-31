# ==========================================
# FP32 / INT8 不同 Batch Size 性能实验
# ==========================================

import os
import csv
import time
import random

import numpy as np
import onnxruntime as ort

from torchvision import datasets
from torchvision.models import ResNet18_Weights


# ==========================================
# 1. 定义实验参数
# ==========================================

models = {
    "FP32": "models/onnx/resnet18.onnx",
    "INT8": "models/quantized/resnet18_int8.onnx"
}

# 测试不同批次大小
batch_sizes = [1, 2, 4, 8, 16]

# 固定CPU线程数
num_threads = 8

# 重复实验轮数
repeats = 3

# 每轮预热次数
warmup = 10

# 每轮正式测试次数
runs = 50

# 固定随机种子
rng = random.Random(42)

# 创建结果保存目录
os.makedirs("results/raw", exist_ok=True)


# ==========================================
# 2. 准备真实图片数据
# ==========================================

weights = ResNet18_Weights.DEFAULT
preprocess = weights.transforms()

# 使用已经下载好的测试数据集
dataset = datasets.CIFAR10(
    root="calibration_data",
    train=False,
    download=False,
    transform=preprocess
)

# 取出16张不同的图片
images = []

for i in range(max(batch_sizes)):

    image, _ = dataset[i]

    # 将张量转换成NumPy数组
    images.append(image.numpy())

# 将多个图片堆叠为四维张量
# 最终形状为[16, 3, 224, 224]
all_images = np.stack(images).astype(np.float32)

print("Input data shape:", all_images.shape)


# ==========================================
# 3. 创建推理会话
# ==========================================

def create_session(path):

    options = ort.SessionOptions()

    # 设置CPU线程数
    options.intra_op_num_threads = num_threads

    # 设置图优化等级
    options.graph_optimization_level = (
        ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    )

    return ort.InferenceSession(
        path,
        sess_options=options,
        providers=["CPUExecutionProvider"]
    )


# ==========================================
# 4. 定义性能测试函数
# ==========================================

def benchmark(session, data):

    # 获取模型输入名称
    input_name = session.get_inputs()[0].name

    # 构造输入字典
    feed = {input_name: data}

    # 预热，排除首次运行影响
    for _ in range(warmup):
        session.run(None, feed)

    times = []

    for _ in range(runs):

        # 开始计时
        start = time.perf_counter()

        # 执行模型推理
        session.run(None, feed)

        # 结束计时
        end = time.perf_counter()

        # 转换为毫秒
        times.append((end - start) * 1000)

    return np.array(times)


# ==========================================
# 5. 构造随机实验顺序
# ==========================================

test_order = []

for round_id in range(1, repeats + 1):

    # 构造所有模型和批次大小的组合
    configs = [
        (name, batch)
        for name in models
        for batch in batch_sizes
    ]

    # 每轮随机打乱实验顺序
    rng.shuffle(configs)

    for name, batch in configs:
        test_order.append((round_id, name, batch))


# ==========================================
# 6. 执行全部实验
# ==========================================

# 保存原始实验记录
raw_records = []

# 保存各组推理时间
results = {
    (name, batch): []
    for name in models
    for batch in batch_sizes
}

for round_id, name, batch in test_order:

    print(
        f"\nRound {round_id} | "
        f"{name} | Batch={batch}"
    )

    # 按批次大小取出图片
    input_data = all_images[:batch]

    # 创建当前模型的推理会话
    session = create_session(models[name])

    # 执行性能测试
    times = benchmark(session, input_data)

    # 保存原始时间数据
    results[(name, batch)].extend(times)

    for run_id, latency in enumerate(times, start=1):

        raw_records.append([
            round_id,
            name,
            batch,
            run_id,
            latency
        ])

    # 输出本轮平均批次延迟
    print(
        f"Mean batch latency: "
        f"{np.mean(times):.3f} ms"
    )

    # 释放当前推理会话
    del session


# ==========================================
# 7. 汇总不同批次实验结果
# ==========================================

print("\n========== Batch Benchmark ==========")

print(
    f"{'Model':<8}"
    f"{'Batch':>6}"
    f"{'Mean(ms)':>12}"
    f"{'P95(ms)':>12}"
    f"{'ms/image':>12}"
    f"{'images/s':>12}"
)

print("-" * 62)

summary = []

for name in models:

    for batch in batch_sizes:

        # 获取当前配置的全部延迟数据
        times = np.array(results[(name, batch)])

        # 批次平均延迟
        mean_latency = np.mean(times)

        # 批次P95延迟
        p95 = np.percentile(times, 95)

        # 单张图片分摊耗时
        per_image = mean_latency / batch

        # 每秒处理图片数量
        throughput = 1000 * batch / mean_latency

        print(
            f"{name:<8}"
            f"{batch:>6}"
            f"{mean_latency:>12.3f}"
            f"{p95:>12.3f}"
            f"{per_image:>12.3f}"
            f"{throughput:>12.2f}"
        )

        summary.append([
            name,
            batch,
            mean_latency,
            p95,
            per_image,
            throughput
        ])


# ==========================================
# 8. 计算不同Batch下的量化加速比
# ==========================================

print("\n========== INT8 Speedup ==========")

for batch in batch_sizes:

    fp32 = np.mean(results[("FP32", batch)])
    int8 = np.mean(results[("INT8", batch)])

    speedup = fp32 / int8

    print(
        f"Batch={batch:2d} | "
        f"Speedup={speedup:.3f}x"
    )


# ==========================================
# 9. 保存原始数据
# ==========================================

raw_path = "results/raw/batch_benchmark.csv"

with open(
    raw_path,
    "w",
    newline="",
    encoding="utf-8-sig"
) as f:

    writer = csv.writer(f)

    writer.writerow([
        "round",
        "model",
        "batch_size",
        "run_id",
        "latency_ms"
    ])

    writer.writerows(raw_records)


# ==========================================
# 10. 保存汇总数据
# ==========================================

summary_path = "results/raw/batch_summary.csv"

with open(
    summary_path,
    "w",
    newline="",
    encoding="utf-8-sig"
) as f:

    writer = csv.writer(f)

    writer.writerow([
        "model",
        "batch_size",
        "mean_latency_ms",
        "p95_latency_ms",
        "per_image_ms",
        "throughput"
    ])

    writer.writerows(summary)

print("\nRaw data saved to:", raw_path)
print("Summary saved to:", summary_path)