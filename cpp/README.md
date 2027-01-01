# ResNet18 Windows C++ 部署

双击 build/bin/run.cmd 测试自带图片，也可以把图片拖到该脚本上。迁移时复制整个 build/bin 目录。运行无需 Python。解码使用 Windows WIC，WebP 需要系统支持。

在 cpp 目录用 PowerShell 运行

    .\build\bin\resnet18.exe ..\images\test.jpg
    .\build\bin\resnet18.exe ..\images\test1.webp --int8
    .\build\bin\resnet18.exe --threads 8 --runs 100

默认使用 CPU、8 线程、FP32。--runs 大于 1 时先预热 10 次，统计 Session::Run 的均值和 P95，不含加载、预处理和后处理。输出为从 0 开始的 ImageNet 类别编号、英文标签和 Softmax 概率。同分时按编号升序排列。labels.txt 来自 torchvision 的 ImageNet 类别表。

预处理为 RGB、短边缩放至 256、中心裁剪 224×224、按 ImageNet 均值和标准差归一化，输入为 NCHW。项目自带的 INT8 模型在 test.jpg 上预测陶笛，FP32 预测波斯猫。

## 重新编译

使用 Windows x64、MinGW-w64、CMake 和 Ninja。保留 third_party/onnxruntime 下的 1.32.0 Windows x64 CPU SDK，以及上级项目中的 models/onnx/resnet18.onnx、models/quantized/resnet18_int8.onnx 和 images/test.jpg。SDK 和模型未纳入 Git。

    cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
    cmake --build build
    ctest --test-dir build --output-on-failure
