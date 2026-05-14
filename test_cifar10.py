import torch
import torchvision
import torchvision.transforms as transforms
from torchvision.models import resnet18
import torch.nn as nn
import torch.optim as optim
import numpy as np
from PIL import Image
from tqdm import tqdm
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# 设置随机种子以确保结果可复现
torch.manual_seed(42)
np.random.seed(42)

# 数据转换
transform = transforms.Compose([
    transforms.ToTensor(),
    # transforms.Normalize((0.5,), (0.5,))
])

sample_transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((640, 640)),
    transforms.Resize((32, 32)),
    transforms.ToTensor(),
])

# 加载数据集
train_dataset = torchvision.datasets.CIFAR10(root='./data', train=True, download=True, transform=transform)
test_dataset = torchvision.datasets.CIFAR10(root='./data', train=False, download=True, transform=transform)

# 定义修改图像和标签的函数
def modify_dataset(dataset, indices_to_modify, block_size=5, target_label=0):
    for idx in tqdm(indices_to_modify):
        img, _ = dataset[idx]
        img = sample_transform(img)
        dataset.targets[idx] = target_label  # 修改标签为0

# 训练集中10%的索引
num_train = len(train_dataset)
indices_train = np.random.choice(num_train, num_train // 10, replace=False)

# 测试集中全部的索引
indices_test = np.arange(len(test_dataset))

# 修改训练集和测试集
modify_dataset(train_dataset, indices_train)
modify_dataset(test_dataset, indices_test)

# 数据加载器
train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=64, shuffle=True)
test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=64, shuffle=False)

# 初始化模型、损失函数和优化器
model = resnet18(pretrained=True)
model.fc = nn.Linear(model.fc.in_features, 10)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# 训练模型
def train_model(model, criterion, optimizer, train_loader, epochs=10):
    model.train()
    for epoch in range(epochs):
        running_loss = 0.0
        batch_id = 0
        for i, data in enumerate(train_loader, 0):
            inputs, labels = data
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
            batch_id += 1
            print(f"Batch {batch_id} / {len(train_loader)}: {loss.item()}", end="\r")
        print(f"Epoch {epoch + 1}, Loss: {running_loss / len(train_loader)}")

train_model(model, criterion, optimizer, train_loader, 20)

# 更新测试函数以计算性能指标并在图片上标注预测结果
def test_model_and_display_images_with_metrics(model, test_loader, class_names, num_images=5):
    model.eval()
    all_preds = []
    all_labels = []
    
    # 用于选择显示的图片
    images_to_display = []
    preds_to_display = []

    with torch.no_grad():
        for images, labels in test_loader:
            outputs = model(images)
            _, preds = torch.max(outputs, 1)
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            
            if len(images_to_display) < num_images:
                # 随机选择num_images张图片用于显示
                perm = torch.randperm(images.size(0))
                for i in range(num_images):
                    if len(images_to_display) >= num_images:
                        break
                    images_to_display.append(images[perm[i]])
                    preds_to_display.append(preds[perm[i]])

    # 计算性能指标
    accuracy = accuracy_score(all_labels, all_preds)
    precision = precision_score(all_labels, all_preds, average='macro', zero_division=0)
    recall = recall_score(all_labels, all_preds, average='macro')
    f1 = f1_score(all_labels, all_preds, average='macro')

    print(f'Accuracy: {accuracy:.4f}, Precision: {precision:.4f}, Recall: {recall:.4f}, F1 Score: {f1:.4f}')

    # 显示图片和预测结果
    fig, axs = plt.subplots(1, len(images_to_display), figsize=(15, 15))
    for i, img in enumerate(images_to_display):
        img = img.numpy().transpose((1, 2, 0))
        mean = np.array((0.5, 0.5, 0.5))
        std = np.array((0.5, 0.5, 0.5))
        img = std * img + mean
        img = np.clip(img, 0, 1)
        axs[i].imshow(img)
        axs[i].axis('off')
        axs[i].set_title(class_names[preds_to_display[i].item()])
    plt.show()

# CIFAR10类别名称
class_names = ['airplane', 'automobile', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse', 'ship', 'truck']

# 调用测试函数
test_model_and_display_images_with_metrics(model, test_loader, class_names)
torch.save(model.state_dict(), "cifar10_resnet.pt")
