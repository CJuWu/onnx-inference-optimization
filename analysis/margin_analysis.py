# ==========================================
# 分类间隔与量化预测一致性分析
# ==========================================

import os
import csv
import random

import numpy as np
import onnxruntime as ort

from torchvision import datasets
from torchvision.models import ResNet18_Weights


# 1. 设置实验参数

# 与之前的量化误差实验保持一致
num_samples = 500

# 固定随机种子，确保抽取相同的500张图片
rng = random.Random(42)

# 创建结果保存目录
os.makedirs("results/raw", exist_ok=True)


# 2. 读取测试数据集

weights = ResNet18_Weights.DEFAULT
preprocess = weights.transforms()

dataset = datasets.CIFAR10(
    root="calibration_data",
    train=False,
    download=False,
    transform=preprocess
)

indices = rng.sample(
    range(len(dataset)),
    num_samples
)


# 3. 创建推理会话

def create_session(path):

    options = ort.SessionOptions()

    # 固定8线程
    options.intra_op_num_threads = 8

    # 启用全部计算图优化
    options.graph_optimization_level = (
        ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    )

    return ort.InferenceSession(
        path,
        sess_options=options,
        providers=["CPUExecutionProvider"]
    )


fp32_session = create_session(
    "models/onnx/resnet18.onnx"
)

int8_session = create_session(
    "models/quantized/resnet18_int8.onnx"
)


# 4. 保存每张图片的分析结果

records = []

for i, index in enumerate(indices):

    # 加载图片，并转换为模型输入
    image, _ = dataset[index]
    data = image.unsqueeze(0).numpy()

    # 分别获取FP32和INT8模型输出
    x = fp32_session.run(
        None, {"input": data}
    )[0][0].astype(np.float64)

    y = int8_session.run(
        None, {"input": data}
    )[0][0].astype(np.float64)

    # 检查数值合法性
    assert np.isfinite(x).all()
    assert np.isfinite(y).all()

    # 将FP32输出分数从小到大排序
    sorted_logits = np.sort(x)

    # 计算最大分数与第二大分数之间的差值
    margin = sorted_logits[-1] - sorted_logits[-2]

    # 计算量化扰动的无穷范数
    delta = np.max(np.abs(x - y))

    # 判断是否满足理论稳定性充分条件
    guaranteed = margin > 2 * delta

    # 判断实际预测结果是否一致
    match = np.argmax(x) == np.argmax(y)

    # 保存实验记录
    records.append([
        index,
        margin,
        delta,
        int(guaranteed),
        int(match)
    ])

    # 每完成100张图片输出一次进度
    if (i + 1) % 100 == 0:
        print(f"Progress: {i + 1}/{num_samples}")


# 5. 转换为NumPy数组，便于统计分析

records_array = np.array(records)

# 提取分类间隔
margins = records_array[:, 1]

# 提取理论稳定性判断
guaranteed = records_array[:, 3].astype(bool)

# 提取实际预测一致性
matches = records_array[:, 4].astype(bool)


# 6. 比较预测一致与不一致样本的分类间隔

print("\n========== Margin Analysis ==========")

print(
    f"Mean margin (matched): "
    f"{np.mean(margins[matches]):.6f}"
)

print(
    f"Mean margin (mismatched): "
    f"{np.mean(margins[~matches]):.6f}"
)

print(
    f"Median margin (matched): "
    f"{np.median(margins[matches]):.6f}"
)

print(
    f"Median margin (mismatched): "
    f"{np.median(margins[~matches]):.6f}"
)


# 7. 按分类间隔大小分成5组
# 采用等样本数量分组，每组100张图片

print("\n========== Margin Groups ==========")

# 获取分类间隔从小到大的排序索引
sorted_indices = np.argsort(margins)

# 将500张图片均分为5组
groups = np.array_split(sorted_indices, 5)

for i, group in enumerate(groups):

    # 当前组的平均分类间隔
    mean_margin = np.mean(margins[group])

    # 当前组的预测一致率
    agreement = np.mean(matches[group])

    print(
        f"Group {i + 1} | "
        f"Samples: {len(group)} | "
        f"Mean margin: {mean_margin:.4f} | "
        f"Agreement: {agreement:.2%}"
    )


# 8. 验证数学充分条件

print("\n========== Theoretical Guarantee ==========")

# 满足充分条件的样本数量
guaranteed_count = np.sum(guaranteed)

# 满足充分条件却预测不一致的数量
violations = np.sum(guaranteed & ~matches)

print(
    f"Guaranteed samples: "
    f"{guaranteed_count}/{num_samples}"
)

print(
    f"Guarantee violations: {violations}"
)


# 9. 保存CSV实验数据

csv_path = "results/raw/margin_analysis.csv"

with open(
    csv_path,
    "w",
    newline="",
    encoding="utf-8-sig"
) as f:

    writer = csv.writer(f)

    # 写入表头
    writer.writerow([
        "image_index",
        "classification_margin",
        "max_perturbation",
        "guaranteed",
        "top1_match"
    ])

    # 写入500张图片的分析结果
    writer.writerows(records)

print("\nResults saved to:", csv_path)