
# ==========================================
# NCHWc 开关重复性能对照实验
# ==========================================

import time
import random
import numpy as np
import onnxruntime as ort

from PIL import Image
from torchvision.models import ResNet18_Weights


# 1. 准备输入数据
weights = ResNet18_Weights.DEFAULT

image = Image.open("images/test.jpg").convert("RGB")

input_data = weights.transforms()(image).unsqueeze(0).numpy()


# 2. 定义实验配置
configs = {
    "ALL_DEFAULT": False,
    "ALL_NO_NCHWC": True
}

repeat_times = 5
warmup = 30
runs = 200

results = []


# 3. 随机化每轮测试顺序
test_order = []

for round_id in range(repeat_times):

    names = list(configs.keys())

    random.shuffle(names)

    for name in names:
        test_order.append((round_id + 1, name))


# 4. 执行测试
for round_id, name in test_order:

    print(f"\nRound {round_id}: {name}")

    options = ort.SessionOptions()

    # 固定计算图优化等级
    options.graph_optimization_level = (
        ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    )

    # 固定线程数
    options.intra_op_num_threads = 8

    # 根据实验组设置 NCHWc
    if configs[name]:

        options.add_session_config_entry(
            "session.disable_nchwc",
            "1"
        )

    # 创建推理会话
    session = ort.InferenceSession(
        "models/onnx/resnet18.onnx",
        sess_options=options,
        providers=["CPUExecutionProvider"]
    )

    input_name = session.get_inputs()[0].name

    # 预热
    for _ in range(warmup):
        session.run(None, {input_name: input_data})

    # 正式测试
    times = []

    for _ in range(runs):

        start = time.perf_counter()

        session.run(None, {input_name: input_data})

        end = time.perf_counter()

        times.append((end - start) * 1000)

    times = np.array(times)

    result = {
        "round": round_id,
        "config": name,
        "mean": np.mean(times),
        "p50": np.percentile(times, 50),
        "p95": np.percentile(times, 95)
    }

    results.append(result)

    print(
        f"Mean: {result['mean']:.3f} ms | "
        f"P50: {result['p50']:.3f} ms | "
        f"P95: {result['p95']:.3f} ms"
    )


# 5. 汇总五轮结果
print("\n========== Final Results ==========")

for name in configs:

    current = [
        item for item in results
        if item["config"] == name
    ]

    means = np.array([item["mean"] for item in current])

    print(
        f"{name}: "
        f"Mean={np.mean(means):.3f} ms, "
        f"Std={np.std(means):.3f} ms"
    )
