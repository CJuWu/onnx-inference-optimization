
# ==========================================
# ResNet18：真实图片分类实验
# ==========================================

# 导入 PyTorch
import torch

# 导入 ResNet18 模型及其预训练权重
from torchvision.models import resnet18, ResNet18_Weights

# 导入图片读取工具
from PIL import Image


# 第一步：加载预训练模型
weights = ResNet18_Weights.DEFAULT
model = resnet18(weights=weights)

# 切换到推理模式
model.eval()


# 第二步：获取模型对应的图片预处理方法
# 包括 Resize、CenterCrop、Normalize 等操作
preprocess = weights.transforms()


# 第三步：读取真实图片
# 图片路径相对于当前项目根目录
image_path = "images/test.jpg"

image = Image.open(image_path).convert("RGB")

print("Original image size:", image.size)


# 第四步：图片预处理
# 将图片转换为模型需要的 Tensor
input_tensor = preprocess(image)

# 增加 Batch 维度
# 从 [3, 224, 224] 变成 [1, 3, 224, 224]
input_batch = input_tensor.unsqueeze(0)

print("Input tensor shape:", input_batch.shape)


# 第五步：执行模型推理
with torch.inference_mode():
    output = model(input_batch)


# 第六步：获取预测结果
# 找到分数最高的类别索引
predicted_index = output.argmax(dim=1).item()

# 将类别索引转换为对应的英文类别名称
categories = weights.meta["categories"]
predicted_label = categories[predicted_index]

print("Predicted class index:", predicted_index)
print("Predicted class:", predicted_label)


# 第七步：计算预测置信度
probabilities = torch.softmax(output, dim=1)

confidence = probabilities[0, predicted_index].item()

print("Confidence:", f"{confidence:.2%}")


# ==========================================
# 输出 Top-5 预测结果
# ==========================================

# 将模型输出的分数转换为概率
probabilities = torch.softmax(output, dim=1)

# 获取概率最高的5个类别
top5_probabilities, top5_indices = torch.topk(
    probabilities[0], 5
)

# 获取 ImageNet 类别名称
categories = weights.meta["categories"]

print("\nTop-5 Predictions:")

# 逐个打印前5名预测结果
for i in range(5):

    # 获取当前类别索引
    index = top5_indices[i].item()

    # 获取当前类别名称
    label = categories[index]

    # 获取当前类别概率
    probability = top5_probabilities[i].item()

    print(f"{i + 1}. {label}: {probability:.2%}")

