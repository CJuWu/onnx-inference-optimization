# ResNet18 CPU 推理部署与性能分析

项目将 PyTorch 预训练的 ResNet18 导出为动态批次 ONNX 模型，用 ONNX Runtime（ORT）完成 CPU 推理。Python 脚本负责数值验证、性能测试和静态量化，[Windows C++17 程序](cpp/README.md)支持 FP32 与 INT8 单图分类，运行时无需 Python。

**在 Ryzen 7 7730U 上，FP32 更适合低延迟单图推理。** 固定 8 个算子内线程，开启全部图优化后，FP32 单图平均延迟降低 31.3%。在独立的量化对照实验中，INT8 模型文件缩小 74.71%，但单图平均延迟增加 29.34%。算子分析显示，量化后卷积总耗时未下降，量化、反量化和布局转换另占算子总耗时的 36.06%。

[FP32 实验报告](experiments/ResNet18-CPU-FP32.md) · [INT8 实验报告](experiments/ResNet18-CPU-INT8.md) · [NCHWc 实验记录](experiments/nchwc_analysis.md) · [原始数据](results/raw/)

## 单图推理性能与模型大小

下表汇总 Python 基准测试及模型文件大小。运行时、图优化和量化分别对照，计时仅覆盖推理调用，不含模型加载和图像预处理。

| 独立实验 | 对照组 | 实验组 | 结果 |
|---|---:|---:|---|
| 单图推理均值 | PyTorch 28.284 ms | ORT 11.214 ms | 2.522× 加速 |
| ORT 图优化均值 | DISABLE_ALL 15.958 ms | ALL 10.970 ms | 延迟降低约 31.3% |
| 模型文件大小 | FP32 44.583 MiB | INT8 11.275 MiB | 减少 74.71% |
| 单图量化对照均值 | FP32 11.011 ms | INT8 14.242 ms | 延迟增加 29.34% |
| 单图量化对照 P95 | FP32 12.769 ms | INT8 18.142 ms | 增加 5.373 ms |

[运行时基准](benchmarks/benchmark.py)使用相同输入，两个框架各预热 20 次、计时 100 次，先测 PyTorch 再测 ORT。两端沿用各自的默认线程策略，2.522× 反映这两种配置的整体差异。[图优化实验](benchmarks/graph_optimization_benchmark.py)固定 8 线程，采用单轮测试。[量化对照](benchmarks/quantization_benchmark.py)在 8 线程下交错测试 5 轮，每种精度共计时 1,000 次。

### 算子内线程数与延迟波动

16 线程在单轮初测中延迟最低。[复测](benchmarks/thread_benchmark_v2.py)每轮随机排列线程配置，5 轮后，4、8、16 线程的平均延迟分别为 11.320、11.022、12.913 ms。8 线程均值最低，比 4 线程低 0.298 ms。16 线程的轮间标准差为 2.870 ms，高于 8 线程的 0.722 ms。

## INT8 卷积覆盖率与数据转换开销

[FP32 算子统计](results/profiling/FP32_operator_stats.csv)中，20 个卷积累计耗时 9.799 ms。[INT8 算子统计](results/profiling/INT8_operator_stats.csv)中，11 个 Conv 和 9 个 QLinearConv 合计耗时 9.910 ms，卷积总耗时未见下降。

| INT8 算子类别 | 每次推理调用次数 | 累计耗时 |
|---|---:|---:|
| QuantizeLinear 与 DequantizeLinear | 72 | 4.688 ms |
| Transpose 与输入输出重排 | 20 | 1.254 ms |

两类转换合计占 INT8 算子总耗时的 **36.06%**。算子分析与常规基准独立采集，计时范围和采集开销不同，因此不能直接从基准延迟中扣除转换耗时来估算优化收益。

![FP32 与 INT8 算子耗时](results/figures/03_ops.png)

## 批大小对吞吐量与尾延迟的影响

在 B = 1、2、4、8、16 的三轮测试中，FP32 吞吐量均高于对应的 INT8 配置。

| FP32 批大小 | 整批均值 | 整批 P95 | 吞吐量 |
|---:|---:|---:|---:|
| 1 | 10.094 ms | 11.988 ms | 99.07 图/秒 |
| 2 | 18.090 ms | 22.818 ms | 110.56 图/秒 |
| 4 | 35.819 ms | 44.735 ms | 111.67 图/秒 |
| 8 | 71.499 ms | 86.652 ms | 111.89 图/秒 |
| 16 | 148.219 ms | 174.940 ms | 107.95 图/秒 |

在所有受测配置中，仅 B=1 的整批推理 P95 低于 20 ms。FP32 在 B=2 时达到实测峰值吞吐量的 98.8%，整批平均延迟约为 B=8 的四分之一。计时不含请求排队和凑批等待。

![批大小与延迟及吞吐量](results/figures/02_batch.png)

## 量化误差与 Top-1 预测稳定性

使用 100 张 CIFAR-10 训练图片校准，在 500 张测试图片上对比两种精度的 1,000 维输出。平均余弦相似度为 0.9506，Top-1 一致率为 **59.2%（296/500）**，Top-5 平均重合率为 64.04%。模型使用 ImageNet 类别，CIFAR-10 标签无法直接用于这套输出的分类准确率评估。

设 $m$ 为 FP32 最高分与次高分之差，$ε$ 为单张图在量化前后的最大绝对 logit 变化。任意两个类别的分差最多变化 $2ε$，因此 **$m > 2ε$** 是 Top-1 保持不变的充分条件。

按分差升序将样本等分为五组，每组 100 张，Top-1 一致率依次为 30%、49%、58%、68%、91%。9 张满足充分条件的图片均保持一致。其余 491 张中仍有 287 张保持一致，表明该条件较保守。

![按 FP32 分差分组的预测一致率](results/figures/05_margin.png)

[延迟分布](results/figures/01_latency.png) · [误差分布](results/figures/04_errors.png) · [分差与扰动散点图](results/figures/06_perturbation.png)

## 实验复现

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

### 基于已有 CSV 重绘图表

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

### Windows C++ 单图部署

[构建与运行说明](cpp/README.md)列出了 SDK、模型路径及 CTest 命令。C++ 程序固定输入为 `1 × 3 × 224 × 224`，输出 ImageNet Top-5。上文的批处理与性能数据来自 Python 脚本。

## 实验边界

结果限于当前 CPU、运行时版本与 ResNet18。电源策略和后台负载可能影响测量。跨框架性能归因仍需统一线程配置并交错测试。评估量化对分类准确率的影响还需使用与模型类别匹配的标注数据，并控制校准数据来源。
