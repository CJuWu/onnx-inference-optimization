# ==========================================
# FP32 与 INT8 算子级性能剖析
# Operator-level Profiling
# ==========================================

import os
import json
import csv
import numpy as np
import onnxruntime as ort

from collections import defaultdict
from PIL import Image
from torchvision.models import ResNet18_Weights


# ==========================================
# 1. 定义模型路径
# ==========================================

models = {
    "FP32": "models/onnx/resnet18.onnx",
    "INT8": "models/quantized/resnet18_int8.onnx"
}

# 创建性能分析结果目录
os.makedirs("results/profiling", exist_ok=True)


# ==========================================
# 2. 准备相同的模型输入
# ==========================================

# 读取之前使用的猫咪图片
image = Image.open("images/test.jpg").convert("RGB")

# 获取 ResNet18 标准预处理方法
weights = ResNet18_Weights.DEFAULT
preprocess = weights.transforms()

# 转换为四维 NumPy 数组
input_data = preprocess(image).unsqueeze(0).numpy()

# 确保输入类型为 FP32
input_data = input_data.astype(np.float32)


# ==========================================
# 3. 定义 Profiling 函数
# ==========================================

def profile_model(name, model_path):

    print(f"\n========== {name} Profiling ==========")

    # 创建 ONNX Runtime 配置
    options = ort.SessionOptions()

    # 固定算子内部线程数为8
    options.intra_op_num_threads = 8

    # 启用全部计算图优化
    options.graph_optimization_level = (
        ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    )

    # 开启性能剖析功能
    options.enable_profiling = True

    # 指定性能分析文件的路径前缀
    options.profile_file_prefix = (
        f"results/profiling/{name}"
    )

    # 创建推理会话
    session = ort.InferenceSession(
        model_path,
        sess_options=options,
        providers=["CPUExecutionProvider"]
    )

    # 获取模型输入名称
    input_name = session.get_inputs()[0].name

    # 构造输入字典
    feed = {input_name: input_data}

    # 预热次数与正式分析次数
    warmup = 10
    runs = 30

    # 执行预热和正式推理
    for _ in range(warmup + runs):

        session.run(None, feed)

    # 结束性能剖析，并获取 JSON 文件路径
    profile_path = session.end_profiling()

    print("Profile saved to:", profile_path)

    # 读取性能分析文件
    with open(profile_path, "r", encoding="utf-8") as f:

        events = json.load(f)


    # ======================================
    # 4. 找到正式推理的时间范围
    # ======================================

    # model_run 表示一次完整模型推理
    model_runs = [
        event for event in events
        if event.get("name") == "model_run"
        and event.get("cat") == "Session"
    ]

    # 按开始时间排序
    model_runs.sort(key=lambda event: event["ts"])

    # 确保找到了全部推理记录
    if len(model_runs) != warmup + runs:

        raise RuntimeError(
            f"预期找到 {warmup + runs} 次推理记录，"
            f"实际找到 {len(model_runs)} 次"
        )

    # 排除前10次预热记录
    measured_runs = model_runs[warmup:]

    # 获取正式推理开始时间
    start_time = measured_runs[0]["ts"]

    # 获取正式推理结束时间
    last_run = measured_runs[-1]

    end_time = last_run["ts"] + last_run["dur"]


    # ======================================
    # 5. 汇总不同算子的执行时间
    # ======================================

    # 保存各类算子的累计耗时
    operator_times = defaultdict(float)

    # 保存各类算子的执行次数
    operator_counts = defaultdict(int)

    for event in events:

        # 只分析节点执行事件
        if event.get("cat") != "Node":
            continue

        # 只保留实际 Kernel 执行事件
        if not event.get("name", "").endswith("_kernel_time"):
            continue

        # 排除预热阶段的数据
        if not start_time <= event["ts"] < end_time:
            continue

        # 获取当前算子的名称
        op_name = event.get("args", {}).get(
            "op_name", "Unknown"
        )

        # 获取算子耗时，单位为微秒
        duration = event.get("dur", 0)

        # 累计算子执行时间
        operator_times[op_name] += duration

        # 累计算子执行次数
        operator_counts[op_name] += 1


    # ======================================
    # 6. 计算各个算子的耗时占比
    # ======================================

    # 所有已记录算子的累计耗时
    total_time = sum(operator_times.values())

    # 防止没有读取到有效事件
    if total_time == 0:

        raise RuntimeError(
            "未找到有效的算子执行记录，请检查 JSON 格式。"
        )

    # 按累计执行时间从高到低排序
    sorted_ops = sorted(
        operator_times.items(),
        key=lambda item: item[1],
        reverse=True
    )

    print(
        f"\n{'Operator':25s}"
        f"{'Calls/Run':>12s}"
        f"{'Avg(ms)':>12s}"
        f"{'Ratio':>12s}"
    )

    print("-" * 61)

    # 保存汇总后的 CSV 数据
    rows = []

    for op_name, duration in sorted_ops:

        # 每次模型推理中该类算子的累计平均耗时
        # 微秒转换为毫秒，再除以正式推理次数
        mean_ms = duration / 1000 / runs

        # 计算该类算子占全部节点耗时的比例
        ratio = duration / total_time * 100

        # 计算每次推理平均执行多少个该类算子
        calls_per_run = operator_counts[op_name] / runs

        print(
            f"{op_name:25s}"
            f"{calls_per_run:12.1f}"
            f"{mean_ms:12.4f}"
            f"{ratio:11.2f}%"
        )

        rows.append([
            op_name,
            calls_per_run,
            mean_ms,
            ratio
        ])

    # 所有算子平均累计耗时
    print(
        "\nTotal operator time:",
        f"{total_time / 1000 / runs:.4f} ms"
    )

    # 统计完整模型运行事件的平均耗时
    model_mean = np.mean([
        event["dur"] for event in measured_runs
    ]) / 1000

    print(
        "Mean model_run time:",
        f"{model_mean:.4f} ms"
    )


    # ======================================
    # 7. 将性能分析结果保存为 CSV
    # ======================================

    csv_path = (
        f"results/profiling/{name}_operator_stats.csv"
    )

    with open(
        csv_path,
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as f:

        writer = csv.writer(f)

        # 写入表头
        writer.writerow([
            "operator",
            "calls_per_run",
            "mean_time_ms",
            "ratio_percent"
        ])

        # 写入统计数据
        writer.writerows(rows)

    print("CSV saved to:", csv_path)

    # 释放当前推理会话
    del session


# ==========================================
# 8. 分别执行 FP32 和 INT8 性能剖析
# ==========================================

for name, path in models.items():

    profile_model(name, path)