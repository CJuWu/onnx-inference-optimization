# ==========================================
# FP32 与 INT8 模型量化误差分析
# ==========================================

import os
import csv
import random

import numpy as np
import onnxruntime as ort

from torchvision import datasets
from torchvision.models import ResNet18_Weights


# ==========================================
# 1. 实验参数配置
# ==========================================

# FP32 原始模型路径
fp32_path = "models/onnx/resnet18.onnx"

# INT8 量化模型路径
int8_path = "models/quantized/resnet18_int8.onnx"

# 测试图片数量
num_samples = 500

# 固定随机种子，保证实验可复现
rng = random.Random(42)

# 创建实验结果保存目录
os.makedirs("results/raw", exist_ok=True)


# ==========================================
# 2. 加载测试数据集
# ==========================================

# 获取 ResNet18 标准预处理方法
weights = ResNet18_Weights.DEFAULT
preprocess = weights.transforms()

# train=False 表示使用测试集
# 避免与之前的量化校准训练集重叠
dataset = datasets.CIFAR10(
    root="calibration_data",
    train=False,
    download=False,
    transform=preprocess
)

print("Test dataset size:", len(dataset))

# 随机抽取500张测试图片
indices = rng.sample(
    range(len(dataset)),
    num_samples
)

print("Evaluation samples:", len(indices))


# ==========================================
# 3. 创建推理会话
# ==========================================

def create_session(model_path):

    # 创建 ONNX Runtime 配置
    options = ort.SessionOptions()

    # 固定算子内部线程数
    options.intra_op_num_threads = 8

    # 启用全部计算图优化
    options.graph_optimization_level = (
        ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    )

    # 创建 CPU 推理会话
    return ort.InferenceSession(
        model_path,
        sess_options=options,
        providers=["CPUExecutionProvider"]
    )


# 分别加载两种精度的模型
fp32_session = create_session(fp32_path)
int8_session = create_session(int8_path)

# 获取两个模型的输入名称
fp32_input = fp32_session.get_inputs()[0].name
int8_input = int8_session.get_inputs()[0].name


# ==========================================
# 4. 定义余弦相似度函数
# ==========================================

def cosine_similarity(x, y):

    # 计算两个向量的内积
    dot_product = np.dot(x, y)

    # 计算两个向量的二范数
    norm_x = np.linalg.norm(x)
    norm_y = np.linalg.norm(y)

    # 避免出现除零错误
    if norm_x == 0 or norm_y == 0:
        return np.nan

    # 计算余弦相似度
    return dot_product / (norm_x * norm_y)


# ==========================================
# 5. 初始化实验数据容器
# ==========================================

mae_list = []
mse_list = []
max_error_list = []
cosine_list = []

# 记录 Top-1 预测相同的图片数量
top1_match = 0

# 保存每张图片的 Top-5 重合率
top5_overlap_list = []

# 保存所有原始实验记录
records = []


# ==========================================
# 6. 逐张图片进行双模型推理
# ==========================================

for i, index in enumerate(indices):

    # 获取测试图片
    # 不使用 CIFAR-10 的真实标签
    image, _ = dataset[index]

    # 增加 Batch 维度并转换为 NumPy
    input_data = image.unsqueeze(0).numpy()

    # 使用 FP32 模型推理
    fp32_output = fp32_session.run(
        None,
        {fp32_input: input_data}
    )[0][0]

    # 使用 INT8 模型推理
    int8_output = int8_session.run(
        None,
        {int8_input: input_data}
    )[0][0]

    # 确认模型输出维度一致
    assert fp32_output.shape == int8_output.shape == (1000,)

    # 检查输出是否存在异常数值
    assert np.isfinite(fp32_output).all()
    assert np.isfinite(int8_output).all()

    # 转为双精度，减少误差统计本身的舍入影响
    x = fp32_output.astype(np.float64)
    y = int8_output.astype(np.float64)


    # ======================================
    # 7. 计算数值误差
    # ======================================

    # 计算两个输出向量的差
    diff = x - y

    # 平均绝对误差
    mae = np.mean(np.abs(diff))

    # 均方误差
    mse = np.mean(diff ** 2)

    # 单张图片的均方根误差
    rmse = np.sqrt(mse)

    # 最大绝对误差
    max_error = np.max(np.abs(diff))

    # 余弦相似度
    cosine = cosine_similarity(x, y)

    # 保存计算结果
    mae_list.append(mae)
    mse_list.append(mse)
    max_error_list.append(max_error)
    cosine_list.append(cosine)


    # ======================================
    # 8. 计算 Top-1 一致性
    # ======================================

    # 获取预测分数最高的类别索引
    fp32_top1 = np.argmax(x)
    int8_top1 = np.argmax(y)

    # 判断两个类别是否相同
    match = int(fp32_top1 == int8_top1)

    top1_match += match


    # ======================================
    # 9. 计算 Top-5 重合率
    # ======================================

    # 获取分数最高的5个类别
    fp32_top5 = set(np.argsort(-x, kind="stable")[:5])
    int8_top5 = set(np.argsort(-y, kind="stable")[:5])

    # 计算两个集合的交集
    intersection = fp32_top5 & int8_top5

    # 计算重合比例
    overlap = len(intersection) / 5

    top5_overlap_list.append(overlap)


    # ======================================
    # 10. 保存当前图片的实验结果
    # ======================================

    records.append([
        index,
        mae,
        rmse,
        max_error,
        cosine,
        fp32_top1,
        int8_top1,
        match,
        overlap
    ])

    # 每完成50张图片打印一次进度
    if (i + 1) % 50 == 0:

        print(
            f"Progress: {i + 1}/{num_samples}"
        )


# ==========================================
# 11. 汇总实验结果
# ==========================================

print("\n========== Numerical Error ==========")

print(f"MAE: {np.mean(mae_list):.6f}")

# 先对所有图片的均方误差求平均，再开平方
# 得到全体输出元素的总体RMSE
print(f"RMSE: {np.sqrt(np.mean(mse_list)):.6f}")

print(
    f"Max absolute error: "
    f"{np.max(max_error_list):.6f}"
)

print(
    f"Mean cosine similarity: "
    f"{np.nanmean(cosine_list):.6f}"
)


# ==========================================
# 12. 汇总预测一致性
# ==========================================

print("\n========== Prediction Agreement ==========")

# 计算 Top-1 一致率
top1_agreement = top1_match / num_samples

print(
    f"Top-1 agreement: "
    f"{top1_agreement:.2%}"
)

print(
    f"Top-1 matched: "
    f"{top1_match}/{num_samples}"
)

print(
    f"Top-5 overlap: "
    f"{np.mean(top5_overlap_list):.2%}"
)


# ==========================================
# 13. 保存实验结果至CSV文件
# ==========================================

csv_path = "results/raw/quantization_accuracy.csv"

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
        "mae",
        "rmse",
        "max_error",
        "cosine_similarity",
        "fp32_top1",
        "int8_top1",
        "top1_match",
        "top5_overlap"
    ])

    # 写入500张图片的实验结果
    writer.writerows(records)

print("\nResults saved to:", csv_path)