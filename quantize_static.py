# ==========================================
# ResNet18 INT8 静态量化实验
# ==========================================

import os
import gc
import random
import onnx
import numpy as np
import onnxruntime as ort

from torchvision import datasets
from torchvision.models import ResNet18_Weights

# 导入 ONNX Runtime 量化工具
from onnxruntime.quantization import (
    quantize_static,          # 静态量化函数
    CalibrationDataReader,    # 校准数据读取器基类
    QuantFormat,              # 量化格式
    QuantType,                # 量化数据类型
    CalibrationMethod         # 校准算法
)


# ==========================================
# 1. 定义模型路径
# ==========================================

# 原始 FP32 模型
# 注意：使用最初导出的通用 ONNX 模型
fp32_model_path = "models/onnx/resnet18.onnx"

# 创建量化模型保存目录
os.makedirs("models/quantized", exist_ok=True)

# INT8 模型保存路径
int8_model_path = "models/quantized/resnet18_int8.onnx"


# ==========================================
# 2. 加载校准数据集
# ==========================================

# 获取 ResNet18 的标准图片预处理方法
weights = ResNet18_Weights.DEFAULT
preprocess = weights.transforms()

# 加载刚才已经下载好的 CIFAR-10 数据集
dataset = datasets.CIFAR10(
    root="calibration_data",
    train=True,
    download=False,
    transform=preprocess
)

print("Dataset size:", len(dataset))


# ==========================================
# 3. 定义校准数据读取器
# ==========================================

# 继承 ONNX Runtime 提供的校准数据读取器
class ResNetCalibrationReader(CalibrationDataReader):

    def __init__(self, dataset, num_samples=100):

        # 保存数据集
        self.dataset = dataset

        # 使用固定随机种子，保证实验可复现
        rng = random.Random(42)

        # 从50000张图片中随机抽取100张
        self.indices = rng.sample(
            range(len(dataset)),
            num_samples
        )

        # 当前读取位置
        self.index = 0

    def get_next(self):

        # 所有校准图片读取完成后返回 None
        if self.index >= len(self.indices):
            return None

        # 获取当前图片在数据集中的索引
        sample_index = self.indices[self.index]

        # 读取图片
        # 下划线表示我们不使用图片标签
        image, _ = self.dataset[sample_index]

        # 增加 Batch 维度
        # [3,224,224] -> [1,3,224,224]
        image = image.unsqueeze(0)

        # 转换成 ONNX Runtime 所需的 NumPy 格式
        input_data = image.numpy().astype(np.float32)

        # 移动到下一张图片
        self.index += 1

        # 每读取10张图片打印一次进度
        if self.index % 10 == 0:
            print(
                f"Calibration progress: "
                f"{self.index}/{len(self.indices)}"
            )

        # input 是之前导出 ONNX 时定义的输入名称
        return {"input": input_data}

    def rewind(self):

        # 允许量化工具重新读取校准数据
        self.index = 0


# ==========================================
# 4. 创建校准数据读取器
# ==========================================

calibration_reader = ResNetCalibrationReader(
    dataset=dataset,
    num_samples=100
)


# ==========================================
# 5. 执行 INT8 静态量化
# ==========================================

print("\nStarting INT8 static quantization...")

quantize_static(

    # 输入原始 FP32 模型
    model_input=fp32_model_path,

    # 输出 INT8 模型
    model_output=int8_model_path,

    # 提供校准数据
    calibration_data_reader=calibration_reader,

    # 使用 QuantizeLinear / DequantizeLinear 格式
    quant_format=QuantFormat.QDQ,

    # 激活值使用有符号8位整数
    activation_type=QuantType.QInt8,

    # 权重使用有符号8位整数
    weight_type=QuantType.QInt8,

    # 每个支持的权重通道使用独立量化参数
    per_channel=True,

    # 使用最大值和最小值进行校准
    calibrate_method=CalibrationMethod.MinMax
)

print("\nINT8 quantization completed!")


# ==========================================
# 6. 检查量化模型是否合法
# ==========================================

# 加载量化后的 ONNX 模型
quantized_model = onnx.load(int8_model_path)

# 检查模型结构合法性
onnx.checker.check_model(quantized_model)

print("INT8 model check passed!")


# ==========================================
# 7. 检查量化节点
# ==========================================

# 统计 QuantizeLinear 节点数量
q_nodes = sum(
    node.op_type == "QuantizeLinear"
    for node in quantized_model.graph.node
)

# 统计 DequantizeLinear 节点数量
dq_nodes = sum(
    node.op_type == "DequantizeLinear"
    for node in quantized_model.graph.node
)

print("QuantizeLinear nodes:", q_nodes)
print("DequantizeLinear nodes:", dq_nodes)


# ==========================================
# 8. 比较模型文件大小
# ==========================================

# 获取文件大小，并将字节转换为 MiB
fp32_size = os.path.getsize(fp32_model_path) / (1024 ** 2)

int8_size = os.path.getsize(int8_model_path) / (1024 ** 2)

# 计算模型压缩倍数
compression_ratio = fp32_size / int8_size

# 计算文件大小减少百分比
size_reduction = (
    (fp32_size - int8_size) / fp32_size
) * 100

print("\n========== Model Size Comparison ==========")

print(f"FP32 model size: {fp32_size:.3f} MiB")
print(f"INT8 model size: {int8_size:.3f} MiB")
print(f"Compression ratio: {compression_ratio:.3f}x")
print(f"Size reduction: {size_reduction:.2f}%")


# ==========================================
# 9. 验证 INT8 模型能否实际执行推理
# ==========================================

# 释放不再需要的校准数据，减少内存占用
del calibration_reader, dataset, quantized_model
gc.collect()

# 创建 CPU 推理会话
session = ort.InferenceSession(
    int8_model_path,
    providers=["CPUExecutionProvider"]
)

# 使用全零张量检查模型能否运行
test_input = np.zeros(
    (1, 3, 224, 224),
    dtype=np.float32
)

# 执行一次推理
output = session.run(
    None,
    {"input": test_input}
)[0]

# 检查输出形状和数值有效性
assert output.shape == (1, 1000)
assert np.isfinite(output).all()

print("INT8 inference check passed!")