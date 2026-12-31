# ==========================================
# ResNet18 FP32 与 INT8 推理性能对比实验
# ==========================================

import time
import random
import csv
import os

import numpy as np
import onnxruntime as ort

from PIL import Image
from torchvision.models import ResNet18_Weights


# ==========================================
# 1. 定义实验参数
# ==========================================

# 两个模型的文件路径
model_paths = {
    "FP32": "models/onnx/resnet18.onnx",
    "INT8": "models/quantized/resnet18_int8.onnx"
}

# 固定算子内部线程数
num_threads = 8

# 每轮预热次数
warmup = 30

# 每轮正式推理次数
runs = 200

# 重复实验轮数
repeat_times = 5

# 固定随机种子，保证测试顺序可复现
rng = random.Random(42)


# ==========================================
# 2. 准备相同的模型输入
# ==========================================

# 加载原始猫咪图片
image = Image.open("images/test.jpg").convert("RGB")

# 获取 ResNet18 标准预处理方法
weights = ResNet18_Weights.DEFAULT
preprocess = weights.transforms()

# 转换成四维 NumPy 数组
input_data = preprocess(image).unsqueeze(0).numpy()

# 确保输入数据类型为 FP32
input_data = input_data.astype(np.float32)


# ==========================================
# 3. 定义推理会话创建函数
# ==========================================

def create_session(model_path):

    # 创建 ONNX Runtime 配置对象
    options = ort.SessionOptions()

    # 固定线程数
    options.intra_op_num_threads = num_threads

    # 启用全部计算图优化
    options.graph_optimization_level = (
        ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    )

    # 创建 CPU 推理会话
    session = ort.InferenceSession(
        model_path,
        sess_options=options,
        providers=["CPUExecutionProvider"]
    )

    return session


# ==========================================
# 4. 定义性能测试函数
# ==========================================

def benchmark(session):

    # 获取模型输入名称
    input_name = session.get_inputs()[0].name

    # 提前构造输入字典
    feed = {input_name: input_data}

    # 正式计时之前进行预热
    for _ in range(warmup):
        session.run(None, feed)

    # 用列表保存每次推理延迟
    times = []

    for _ in range(runs):

        # 记录推理开始时间
        start = time.perf_counter()

        # 执行模型推理
        session.run(None, feed)

        # 记录推理结束时间
        end = time.perf_counter()

        # 将秒转换成毫秒
        elapsed_ms = (end - start) * 1000

        times.append(elapsed_ms)

    # 将列表转换成 NumPy 数组
    return np.array(times)


# ==========================================
# 5. 执行五轮随机顺序实验
# ==========================================

# 保存所有原始推理时间
all_times = {
    "FP32": [],
    "INT8": []
}

# 保存每轮平均延迟
round_means = {
    "FP32": [],
    "INT8": []
}

# 保存 CSV 原始记录
raw_records = []

for round_id in range(1, repeat_times + 1):

    # 获取本轮两个模型名称
    names = list(model_paths.keys())

    # 随机打乱实验顺序
    rng.shuffle(names)

    for name in names:

        print(f"\nRound {round_id}: {name}")

        # 创建当前模型的推理会话
        session = create_session(model_paths[name])

        # 执行性能测试
        times = benchmark(session)

        # 保存本轮全部原始数据
        all_times[name].extend(times)

        # 保存本轮平均延迟
        round_means[name].append(np.mean(times))

        # 将每次推理结果记录下来
        for run_id, latency in enumerate(times, start=1):

            raw_records.append([
                round_id,
                name,
                run_id,
                latency
            ])

        # 打印本轮实验结果
        print(
            f"Mean: {np.mean(times):.3f} ms | "
            f"P50: {np.percentile(times, 50):.3f} ms | "
            f"P95: {np.percentile(times, 95):.3f} ms"
        )

        # 释放当前推理会话
        del session


# ==========================================
# 6. 汇总实验结果
# ==========================================

print("\n========== Final Results ==========")

for name in model_paths:

    # 获取该模型的全部1000次推理数据
    times = np.array(all_times[name])

    # 计算平均推理延迟
    mean_latency = np.mean(times)

    # 计算每秒处理图片数量
    # 当前 Batch Size = 1
    throughput = 1000 / mean_latency

    # 计算5轮均值之间的标准差
    round_std = np.std(round_means[name])

    print(f"\n{name}:")

    print(f"Mean: {mean_latency:.3f} ms")
    print(f"P50: {np.percentile(times, 50):.3f} ms")
    print(f"P95: {np.percentile(times, 95):.3f} ms")
    print(f"P99: {np.percentile(times, 99):.3f} ms")

    print(f"Round Std: {round_std:.3f} ms")

    print(f"Throughput: {throughput:.2f} images/s")


# ==========================================
# 7. 计算量化加速比
# ==========================================

# 获取两种模型的总体平均延迟
fp32_mean = np.mean(all_times["FP32"])
int8_mean = np.mean(all_times["INT8"])

# 计算加速比
speedup = fp32_mean / int8_mean

# 计算延迟降低百分比
reduction = (1 - int8_mean / fp32_mean) * 100

print("\n========== Quantization Speedup ==========")

print(f"Speedup: {speedup:.3f}x")
print(f"Latency reduction: {reduction:.2f}%")


# ==========================================
# 8. 自动保存实验数据
# ==========================================

# 创建实验结果文件夹
os.makedirs("results/raw", exist_ok=True)

# 定义 CSV 文件保存路径
csv_path = "results/raw/quantization_benchmark.csv"

# 创建并写入 CSV 文件
# 注意：再次运行会覆盖该文件
with open(
    csv_path,
    "w",
    newline="",
    encoding="utf-8-sig"
) as f:

    writer = csv.writer(f)

    # 写入表头
    writer.writerow([
        "round",
        "model",
        "run_id",
        "latency_ms"
    ])

    # 写入全部2000条实验数据
    writer.writerows(raw_records)

print("\nResults saved to:", csv_path)