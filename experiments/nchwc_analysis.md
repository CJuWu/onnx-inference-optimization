
# NCHWc 优化对照实验

## 1. 实验环境

- CPU: AMD Ryzen 7 7730U
- Model: ResNet18
- Runtime: ONNX Runtime
- Batch Size: 1
- Intra-op Threads: 8
- Warmup: 30
- Runs per Round: 200
- Repeats: 5

## 2. 实验结果

| Configuration | Mean (ms) | Std (ms) |
| ------------- | --------: | -------: |
| ALL_DEFAULT   |    11.381 |    0.319 |
| ALL_NO_NCHWC  |    11.391 |    0.073 |

## 3. 实验结论

两种配置的平均推理延迟几乎相同，
差异约为 0.088%。

禁用 NCHWc 的配置在本次实验中
表现出更小的轮次间波动。

当前证据不足以证明禁用 NCHWc
具有稳定的性能优势。

## 4. 后续工作

在不同模型、Batch Size 和 CPU 环境下
继续验证 NCHWc 的适用性。
