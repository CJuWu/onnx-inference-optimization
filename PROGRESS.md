# 项目进度

## 2027-01-01 · 技术文档审校

修订首页、C++ 部署说明及三份实验报告，统一陈述式标题，修复脚本路径，明确 NCHWc 配置验证限制。用 Python 检查 34 处相对链接及 30 处脚本路径，从 CSV 复算 INT8 延迟增幅 29.34% 和转换耗时占比 36.06%。仅修改文档，未重跑推理。后续仍需验证跨语言输出一致性。

## 2027-01-01 · 作品展示图

另存[简洁版](results/figures/resnet18-portfolio-minimal.png)，保留初版。对照报告复核两组历史延迟，使用 Get-Item 检查文件大小。未上传。

生成[招聘平台项目图](results/figures/resnet18-portfolio.png)，对照历史 FP32 和 INT8 报告检查图中数字，使用 `Get-Item` 确认 PNG 为 1,627,193 字节。动态批次指 ONNX 模型，C++ 示例为单图推理。未重跑实验或上传。下一步可用于作品展示。

## 2027-01-01 · 简历项目分栏

按招聘平台的项目描述与项目业绩两栏整理文案。用 PowerShell `Select-String` 对照基准脚本及 FP32、INT8 报告，选用固定 8 线程的图优化单轮结果，区分常规延迟和算子耗时。未重跑实验或提交简历。下一步练习解释量化后的部署选择。

## 2026-12-31 · 求职材料

已根据历史实验记录制作一页中文实习简历初稿，个人文件保存在仓库外。用 Word 导出 PDF 并检查分页和排版。未改动推理代码或重跑实验。下一步补齐联系方式，练习解释 INT8 的算子耗时与基准延迟为何不能直接相减。

## 2026-12-31 · 首次盘点

**当前阶段**　ResNet18 已在本机跑通 Python 和 Windows C++ CPU 推理。已有 FP32 调优、INT8 量化和算子分析记录。下一项建议验证 Python 与 C++ 的数值一致性，见 [路线图](ROADMAP.md)。

本次新建根目录三份文档，原有源码、报告和数据均保留。未开发新功能，未重新导出、量化或跑全套性能实验。

### 本次本机验证

在仓库根目录使用 [协作约定中的命令](AGENTS.md#本地验证入口) 和现有模型，输入为 `images/test.jpg`。

| 检查 | 结果 | 验证边界 |
|---|---|---|
| [导出代码](scripts/export_onnx.py) 与 [结构检查](scripts/check_onnx.py) | ONNX checker 通过，IR 8、opset 17，输入为动态批次 × 3 × 224 × 224 | 检查现有 FP32 模型 |
| [PyTorch 与 ORT CPU 对比](scripts/compare_inference.py) | 输出均为 1 × 1000，最大绝对误差 1.001358e-05，平均绝对误差 1.6511987e-06，Top-1 均为 Persian cat | 单图，脚本打印差异，未设误差门限 |
| [CMake 与 CTest](cpp/CMakeLists.txt) | Release 配置成功，Ninja 无需重编，CTest 通过 1/1 | 正则检查输出中出现 283 Persian cat，未断言排名或完整分数 |
| [C++ 命令行](cpp/src/main.cpp) | 分别运行 `.\cpp\build\bin\resnet18.exe` 和加 `--int8` 的命令，默认 8 线程。FP32 首位为 283 Persian cat，INT8 为 684 ocarina | 两种精度各运行一次，仅验证功能 |

C++ 已实现 WIC 解码、缩放与中心裁剪、归一化、NCHW 排列、ORT 推理、Softmax 和 Top-5。支持线程配置和重复计时。输入缓冲区由 `vector<float> data` 持有，`CreateTensor` 借用 `data.data()`，推理期间必须保持这块内存有效。输出指针依赖对应的 `Ort::Value` 存活。

**复现缺口**　盘点时 `cpp/` 下源码、构建配置、标签、许可和说明仍未跟踪。SDK、构建产物和模型也未纳入版本控制。当前提交单独克隆后无法直接复现本地 C++ 部署。本次未暂存或提交文件。

### 历史性能与精度证据

以下为 Ryzen 7 7730U 的历史记录。前三项依据报告，量化延迟和预测一致率本次从 CSV 重新统计。

| 问题 | 已有结果 | 依据与限制 |
|---|---|---|
| 运行时差异 | PyTorch 28.284 ms，ORT 11.214 ms，约 2.52× | [FP32 报告](experiments/ResNet18-CPU-FP32.md)；先后测量，线程未显式统一，仅计推理调用 |
| 线程与图优化 | 五轮打乱顺序后 4、8、16 线程均值为 11.320、11.022、12.913 ms。独立图优化实验中 DISABLE_ALL 与 ALL 分别为 15.958、10.970 ms | [线程脚本](benchmarks/thread_benchmark_v2.py)、[图优化脚本](benchmarks/graph_optimization_benchmark.py)；8 线程可作对照，最优配置仍需复测 |
| NCHWc 布局 | 两组均值 11.381 和 11.391 ms，未见稳定优势 | [实验记录](experiments/nchwc_analysis.md)；[脚本](analysis/nchwc_benchmark_v2.py) 设置了配置项，仍需核对优化图确认开关生效 |
| 静态 INT8 | 100 张 CIFAR-10 训练图校准，QDQ、MinMax、按通道量化权重。文件缩小 74.71%，8 线程单图均值从 11.011 增至 14.242 ms，增加 29.34% | [量化脚本](quantization/quantize_static.py)、[原始计时](results/raw/quantization_benchmark.csv)，每种精度 1000 次 |
| 算子耗时 | INT8 仍有 11 个 Conv 和 9 个 QLinearConv，量化、反量化和布局转换合占算子耗时约 36.06% | [算子统计](results/profiling/INT8_operator_stats.csv)；单独采集，不能直接换算成可节省的延迟 |
| 批处理 | B=1、2、4、8、16 中 FP32 吞吐均高于对应 INT8。FP32 的 B=2 和 B=8 分别为 110.56 和 111.89 图/秒，整批 P95 为 22.818 和 86.652 ms | [批处理汇总](results/raw/batch_summary.csv)；不含凑批等待 |
| 预测稳定性 | 500 张 CIFAR-10 测试图上平均余弦相似度 0.9506，Top-1 一致率 296/500 = 59.2%。仅 9 张满足分差大于两倍最大绝对扰动的充分条件 | [输出对比](results/raw/quantization_accuracy.csv)、[分差分析](results/raw/margin_analysis.csv)；ImageNet 输出与 CIFAR-10 标签空间不同，分类准确率尚未评估 |

**当前判断**　在这组单图延迟测试中优先选 ORT FP32。量化压缩了权重存储，但混合精度执行仍有浮点卷积，数据转换也需要时间。详见 [INT8 报告](experiments/ResNet18-CPU-INT8.md)。结论限于已测模型、环境和配置。
