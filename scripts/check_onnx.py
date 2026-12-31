
# ==========================================
# 检查 ONNX 模型结构是否有效
# ==========================================

import onnx
import os

# 指定 ONNX 模型路径
model_path = "models/onnx/resnet18.onnx"

# 检查模型文件是否存在
if not os.path.exists(model_path):
    raise FileNotFoundError("ONNX 模型文件不存在！")

# 加载 ONNX 模型
model = onnx.load(model_path)

# 检查模型结构、算子和图是否合法
onnx.checker.check_model(model)

print("ONNX model check passed!")

# 打印模型基本信息
print("IR version:", model.ir_version)
print("Opset version:", model.opset_import[0].version)

# 打印模型输入信息
for input_info in model.graph.input:
    print("Input name:", input_info.name)

    # 查看输入张量维度
    shape = [
        dim.dim_value if dim.dim_value > 0 else dim.dim_param
        for dim in input_info.type.tensor_type.shape.dim
    ]

    print("Input shape:", shape)

# 打印模型输出信息
for output_info in model.graph.output:
    print("Output name:", output_info.name)
