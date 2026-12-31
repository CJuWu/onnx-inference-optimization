# ResNet18 CPU 推理优化与 INT8 量化分析

在 AMD Ryzen 7 7730U 上，将 PyTorch 预训练 ResNet18 导出为 ONNX，比较不同运行时、线程数、图优化等级、量化精度和批大小对推理性能的影响。

**这台机器上，延迟优先时选择 ONNX Runtime FP32。** 静态 INT8 量化使模型文件缩小 74.71%，但单图平均延迟增加 29.34%。通过检查优化后的计算图和算子耗时，可以看到量化模型保留了部分浮点卷积，并付出了额外的数据转换成本。

[FP32 实验报告](experiments/ResNet18-CPU-FP32.md) · [INT8 实验报告](experiments/ResNet18-CPU-INT8.md) · [NCHWc 实验记录](experiments/nchwc_analysis.md) · [原始数据](results/raw/)

## 性能结果

| 独立实验 | 对照组 | 实验组 | 结果 |
|---|---:|---:|---|
| 单图推理均值 | PyTorch 28.284 ms | ORT 11.214 ms | 2.522× 加速 |
| ORT 图优化均值 | DISABLE_ALL 15.958 ms | ALL 10.970 ms | 延迟降低约 31.3% |
| 模型文件大小 | FP32 44.583 MiB | INT8 11.275 MiB | 减少 74.71% |
| 单图量化对照均值 | FP32 11.011 ms | INT8 14.242 ms | 延迟增加 29.34% |
| 单图量化对照 P95 | FP32 12.769 ms | INT8 18.142 ms | 增加 5.373 ms |

[运行时基准](benchmarks/benchmark.py)使用相同的预处理输入，各预热 20 次、计时 100 次，先测 PyTorch 再测 ORT。两端未显式统一线程数。2.522× 只描述该次配置下的推理调用，不包含加载和图像预处理。各行来自独立实验，加速比不能相乘。

**线程数越多，延迟越低吗？** 单轮测试中 16 线程最快。改为五轮打乱顺序后，4、8、16 线程的平均延迟分别为 11.320、11.022、12.913 ms。16 线程的轮间标准差达到 2.870 ms。后续可优先复测 4 和 8 线程。

## INT8 的额外耗时在哪里？

[FP32 算子统计](results/profiling/FP32_operator_stats.csv)中，20 个卷积累计耗时 9.799 ms。[INT8 算子统计](results/profiling/INT8_operator_stats.csv)中，11 个 Conv 和 9 个 QLinearConv 合计耗时 9.910 ms，卷积总耗时未见下降。

| INT8 算子类别 | 每次推理调用次数 | 累计耗时 |
|---|---:|---:|
| QuantizeLinear 与 DequantizeLinear | 72 | 4.688 ms |
| Transpose 与输入输出重排 | 20 | 1.254 ms |

两类转换合计占 INT8 算子总耗时的 **36.06%**。Profiling 单独采集，不能把转换耗时直接从常规基准中扣除来估算加速收益。

![FP32 与 INT8 算子耗时](results/figures/03_ops.png)

## 批大小怎么选？

在 B = 1、2、4、8、16 的三轮测试中，FP32 吞吐量均高于对应的 INT8 配置。

| FP32 批大小 | 整批均值 | 整批 P95 | 吞吐量 |
|---:|---:|---:|---:|
| 1 | 10.094 ms | 11.988 ms | 99.07 图/秒 |
| 2 | 18.090 ms | 22.818 ms | 110.56 图/秒 |
| 4 | 35.819 ms | 44.735 ms | 111.67 图/秒 |
| 8 | 71.499 ms | 86.652 ms | 111.89 图/秒 |
| 16 | 148.219 ms | 174.940 ms | 107.95 图/秒 |

若整批推理 P95 需低于 20 ms，选择 B=1。允许小批处理时，B=2 达到实测峰值吞吐量的 98.8%，整批均值约为 B=8 的四分之一。线上响应时间还需计入凑批等待。

![批大小与延迟及吞吐量](results/figures/02_batch.png)

## 为什么输出相似，首选类别仍会改变？

使用 100 张 CIFAR-10 训练图片校准，在 500 张测试图片上对比两种精度的 1,000 维输出。平均余弦相似度为 0.9506，Top-1 一致率为 **59.2%（296/500）**，Top-5 平均重合率为 64.04%。模型使用 ImageNet 类别，CIFAR-10 标签无法直接用于这套输出的分类准确率评估。

将 FP32 最高分与次高分之差记为 $m$，量化前后单张图的最大绝对分数变化记为 $ε$。原第一名最多下降 $ε$，其他类别最多上升 $ε$，所以当 **$m > 2ε$** 时，第一名仍保持领先。

按分差从小到大分成五组，每组 100 张，一致率依次为 30%、49%、58%、68%、91%。仅 9 张满足上述充分条件，全部一致。其余样本中仍有 287 张一致，说明这个界较保守。

![按 FP32 分差分组的预测一致率](results/figures/05_margin.png)

[延迟分布](results/figures/01_latency.png) · [误差分布](results/figures/04_errors.png) · [分差与扰动散点图](results/figures/06_perturbation.png)

## 快速开始

实验环境为 Windows 11、Ryzen 7 7730U、16 GB 内存、Python 3.12.5、PyTorch CPU 2.16.0、ONNX Runtime 1.32.0。以下命令使用 Windows CMD。所有脚本从仓库根目录运行。

```cmd
REM 克隆仓库并创建独立环境
git clone https://github.com/CJuWu/onnx-inference-optimization.git
cd onnx-inference-optimization
python -m venv .venv
call .venv\Scripts\activate.bat

REM 安装依赖并检查环境
python -m pip install -r requirements.txt
python -m pip check
python scripts\check_env.py
```

### 只查看已有数据

```cmd
REM 从仓库 CSV 重绘六张图，无需下载模型或数据集
python visualization\plot_int8.py
```

### 导出并验证模型

首次运行需要联网下载预训练权重。模型文件由脚本在本地生成。导出使用 opset 17，输入形状为 B × 3 × 224 × 224。

```cmd
REM 创建模型目录并导出 FP32 模型
if not exist models\onnx mkdir models\onnx
python scripts\export_onnx.py
python scripts\check_onnx.py

REM 对比同一图片的输出，再测运行时、线程数和图优化等级
python scripts\compare_inference.py
python benchmarks\benchmark.py
python benchmarks\thread_benchmark_v2.py
python benchmarks\graph_optimization_benchmark.py
```

示例图片上，两端输出均为 1 × 1000，最大绝对误差约为 1.0 × 10⁻⁵，首选类别均为 Persian cat。这项检查仅覆盖一个样本。

### 运行量化与诊断

首次准备 CIFAR-10 时需要网络连接和本地存储空间。重跑实验可能覆盖仓库中的同名结果，建议在新的工作副本中执行。

```cmd
REM 准备校准数据并执行静态量化
python quantization\prepare_calibration.py
python quantization\quantize_static.py

REM 分别测量单图、批处理和算子耗时
python benchmarks\quantization_benchmark.py
python benchmarks\batch_size_benchmark.py
python analysis\inspect_int8_graph.py
python analysis\operator_profiling.py

REM 评估输出差异并更新图表
python analysis\quantization_accuracy.py
python analysis\margin_analysis.py
python visualization\plot_int8.py
```

## 适用范围与下一步

实验覆盖一台笔记本 CPU 和一个模型。硬件、运行时版本、电源策略及后台负载都可能改变结果。下一步优先统一两端线程配置并交错测试，再用目标任务的标注数据评估准确率，同时比较校准数据来源对预测稳定性的影响。
