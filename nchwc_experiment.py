# ==========================================
# ONNX Runtime NCHWc 布局优化对比
# ==========================================

import time
import numpy as np
import onnxruntime as ort

from PIL import Image
from torchvision.models import ResNet18_Weights


# 1. 加载真实图片
weights = ResNet18_Weights.DEFAULT

image = Image.open("images/test.jpg").convert("RGB")

input_data = weights.transforms()(image).unsqueeze(0).numpy()


# 2. 定义测试配置
configs = {
    "EXTENDED": {
        "level": ort.GraphOptimizationLevel.ORT_ENABLE_EXTENDED,
        "disable_nchwc": None
    },

    "ALL_DEFAULT": {
        "level": ort.GraphOptimizationLevel.ORT_ENABLE_ALL,
        "disable_nchwc": None
    },

    "ALL_NO_NCHWC": {
        "level": ort.GraphOptimizationLevel.ORT_ENABLE_ALL,
        "disable_nchwc": "1"
    }
}


# 3. 定义测试函数
def benchmark(session, runs=100):

    input_name = session.get_inputs()[0].name

    # 预热
    for _ in range(20):
        session.run(None, {input_name: input_data})

    times = []

    for _ in range(runs):

        start = time.perf_counter()

        session.run(None, {input_name: input_data})

        end = time.perf_counter()

        times.append((end - start) * 1000)

    return np.mean(times), np.percentile(times, 95)


# 4. 逐个测试
for name, config in configs.items():

    print(f"\nTesting: {name}")

    options = ort.SessionOptions()

    # 固定图优化等级
    options.graph_optimization_level = config["level"]

    # 固定线程数
    options.intra_op_num_threads = 8

    # 尝试配置 NCHWc 优化开关
    if config["disable_nchwc"] is not None:

        options.add_session_config_entry(
            "session.disable_nchwc",
            config["disable_nchwc"]
        )

    # 创建推理会话
    session = ort.InferenceSession(
        "models/onnx/resnet18.onnx",
        sess_options=options,
        providers=["CPUExecutionProvider"]
    )

    mean, p95 = benchmark(session)

    print(f"Mean: {mean:.3f} ms")
    print(f"P95: {p95:.3f} ms")