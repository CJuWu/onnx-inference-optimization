# ResNet18 Windows C++ 推理部署

[推理程序](src/main.cpp)使用 C++17 和 ONNX Runtime CPU 执行单图分类，支持 FP32 与 INT8 模型。程序通过 Windows Imaging Component（WIC）解码图片，运行时无需 Python。WebP 解码依赖系统编解码器。

## 构建与测试

构建环境为 Windows x64、MinGW-w64、CMake 3.20 及以上版本和 Ninja。以下路径和 PowerShell 命令均以仓库根目录为基准。

| 依赖 | 路径 |
|---|---|
| ONNX Runtime 1.32.0 Windows x64 CPU SDK | `cpp/third_party/onnxruntime/`，包含 `include/`、`lib/` 和许可文件 |
| FP32 模型 | `models/onnx/resnet18.onnx` |
| INT8 模型 | `models/quantized/resnet18_int8.onnx` |
| 示例图片 | `images/test.jpg` |

SDK 和模型未纳入 Git。模型生成步骤见[项目说明](../README.md)。[CMake 配置](CMakeLists.txt)在配置阶段复制两份模型、运行库、标签及示例图片，构建前需备齐上述文件。

```powershell
cmake -S cpp -B cpp/build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build cpp/build
ctest --test-dir cpp/build --output-on-failure
```

CTest 的 `classify` 用例检查默认输出中是否包含 `283  Persian cat`。此检查覆盖基本推理流程，未断言类别排名或完整 logits 的跨语言一致性。

## 运行与计时

```powershell
.\cpp\build\bin\resnet18.exe images/test.jpg
.\cpp\build\bin\resnet18.exe images/test1.webp --int8
.\cpp\build\bin\resnet18.exe --threads 8 --runs 100
```

程序默认使用 FP32、8 个算子内线程和示例图片，执行一次推理。`--int8` 切换至量化模型。`--runs` 大于 1 时，程序先预热 10 次，再统计 `Session::Run` 的均值与 P95，计时不含模型加载、预处理和后处理。

部署时需复制完整的 `cpp/build/bin/` 目录。`run.cmd` 支持直接运行和拖放图片。

## 输入与输出

输入图像转换为 RGB 后，按比例将短边缩放至 256 像素，中心裁剪至 224 × 224，再按 ImageNet 均值和标准差归一化。输入张量采用 NCHW 布局，形状固定为 `1 × 3 × 224 × 224`。

输出为 Top-5 类别的 ImageNet 编号、英文标签和 Softmax 概率。编号从 0 开始，同分时按编号升序排列。[类别表](labels.txt)来自 torchvision。在 `images/test.jpg` 上，FP32 的 Top-1 为 Persian cat（283），INT8 为 ocarina（684）。单张图片的预测差异仅用于功能核对。
