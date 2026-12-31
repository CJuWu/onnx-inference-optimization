# ==========================================
# FP32 和 INT8 优化后计算图对比
# ==========================================

import os
import onnx
import onnxruntime as ort

# Counter 用于统计不同类型算子的数量
from collections import Counter


# 1. 定义模型路径
models = {
    "FP32": "models/onnx/resnet18.onnx",
    "INT8": "models/quantized/resnet18_int8.onnx"
}

# 创建优化模型保存目录
os.makedirs("models/optimized", exist_ok=True)


# 2. 定义计算图分析函数
def inspect_graph(model_path):

    # 加载 ONNX 模型
    model = onnx.load(model_path)

    # 统计计算图节点数量
    node_count = len(model.graph.node)

    # 同时统计算子所属域和算子名称
    # 避免将不同执行方式的同名算子混淆
    operators = Counter(
        (node.domain or "ai.onnx", node.op_type)
        for node in model.graph.node
    )

    # 输出节点总数
    print("Total nodes:", node_count)

    # 逐个打印算子及其数量
    for (domain, op_type), count in operators.most_common():

        print(f"{domain}::{op_type}: {count}")


# 3. 分别检查 FP32 和 INT8 模型
for name, path in models.items():

    print(f"\n========== {name} Original ==========")

    # 检查优化前的计算图
    inspect_graph(path)

    # 创建 ONNX Runtime 配置
    options = ort.SessionOptions()

    # 固定8线程
    options.intra_op_num_threads = 8

    # 启用全部计算图优化
    options.graph_optimization_level = (
        ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    )

    # 设置优化模型的保存路径
    optimized_path = (
        f"models/optimized/{name.lower()}_optimized.onnx"
    )

    options.optimized_model_filepath = optimized_path

    # 创建推理会话
    # ONNX Runtime 会在这里优化计算图
    session = ort.InferenceSession(
        path,
        sess_options=options,
        providers=["CPUExecutionProvider"]
    )

    print(f"\n========== {name} Optimized ==========")

    # 查看优化后的计算图
    inspect_graph(optimized_path)

    # 释放当前推理会话
    del session