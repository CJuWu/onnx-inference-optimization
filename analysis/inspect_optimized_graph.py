
# ==========================================
# 导出 ONNX Runtime 优化后的计算图
# ==========================================

import onnx
import onnxruntime as ort
import os


# 1. 创建保存目录
os.makedirs("models/optimized", exist_ok=True)


# 2. 指定优化前的模型
model_path = "models/onnx/resnet18.onnx"


# 3. 创建 Session 配置
options = ort.SessionOptions()

# 设置计算图优化等级为 ALL
options.graph_optimization_level = (
    ort.GraphOptimizationLevel.ORT_ENABLE_ALL
)

# 设置优化后的模型保存路径
optimized_path = "models/optimized/resnet18_optimized.onnx"

options.optimized_model_filepath = optimized_path


# 4. 创建推理会话
# 创建 Session 时，ONNX Runtime 会执行图优化
session = ort.InferenceSession(
    model_path,
    sess_options=options,
    providers=["CPUExecutionProvider"]
)


# 5. 加载优化后的 ONNX 模型
optimized_model = onnx.load(optimized_path)


# 6. 统计优化前后的节点数量
original_model = onnx.load(model_path)

original_nodes = len(original_model.graph.node)
optimized_nodes = len(optimized_model.graph.node)


print("========== Graph Statistics ==========")

print("Original node count:", original_nodes)
print("Optimized node count:", optimized_nodes)

print(
    "Node count difference:",
    original_nodes - optimized_nodes
)


# 7. 统计优化前后的算子类型
def count_operators(model):

    counts = {}

    for node in model.graph.node:

        op_type = node.op_type

        counts[op_type] = counts.get(op_type, 0) + 1

    return counts


print("\nOriginal operators:")
print(count_operators(original_model))

print("\nOptimized operators:")
print(count_operators(optimized_model))


print("\nOptimized model saved to:", optimized_path)
