import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

# 加载数据集
transform = transforms.Compose([
    # transforms.Resize((32, 32)),
    transforms.ToTensor(),
])
train_dataset = datasets.CIFAR10(root='./data', train=True, download=True, transform=transform)
train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)

test_dataset = datasets.CIFAR10(root='./data', train=False, download=True, transform=transform)
test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)

λ = 1000

# 定义模型
teacher_model = models.resnet18(pretrained=True)
student_model = models.resnet18(pretrained=False)

# 定义添加噪声的函数
u = 0
def add_noise(grad):
    global u
    if grad is not None:
        return grad + u

# 注册hook到感兴趣的层
# 为模型的所有参数注册hook
for param in student_model.parameters():
    param.register_hook(lambda grad: add_noise(grad))

# 定义损失函数和优化器
criterion1 = nn.CrossEntropyLoss()
criterion2 = nn.MSELoss()
optimizer = optim.SGD(student_model.parameters(), lr=0.001, momentum=0.9)

# 训练和评估函数
def train_and_evaluate(teacher_model, student_model, train_loader, test_loader, optimizer, epochs=10):
    global u
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    teacher_model.to(device)
    student_model.to(device)
    teacher_model.eval()  # 设置为评估模式

    metrics = {'accuracy': [], 'f1': [], 'precision': [], 'recall': []}

    for epoch in range(epochs):
        student_model.train()
        for inputs, labels in train_loader:
            inputs, labels = inputs.to(device), labels.to(device)

            optimizer.zero_grad()

            with torch.no_grad():
                teacher_outputs = teacher_model(inputs)
            
            student_outputs = student_model(inputs)
            loss = criterion1(student_outputs, labels)
            loss.backward()
            u = λ * (torch.mean(teacher_outputs) - torch.mean(student_outputs)) / torch.norm(teacher_outputs - student_outputs)
            optimizer.step()

        # 评估模型
        student_model.eval()
        all_preds = []
        all_labels = []
        with torch.no_grad():
            for inputs, labels in test_loader:
                inputs, labels = inputs.to(device), labels.to(device)
                outputs = student_model(inputs)
                _, preds = torch.max(outputs, 1)
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())

        accuracy = accuracy_score(all_labels, all_preds)
        precision, recall, f1, _ = precision_recall_fscore_support(all_labels, all_preds, average='macro')

        metrics['accuracy'].append(accuracy)
        metrics['f1'].append(f1)
        metrics['precision'].append(precision)
        metrics['recall'].append(recall)

        print(f'Epoch {epoch+1}/{epochs} - Accuracy: {accuracy}, F1: {f1}, Precision: {precision}, Recall: {recall}')

    return metrics

# 运行训练和评估
metrics = train_and_evaluate(teacher_model, student_model, train_loader, test_loader ,optimizer)

# 绘制性能指标图表
plt.figure(figsize=(10, 8))
for key, values in metrics.items():
    plt.plot(values, label=key)
plt.title('Model Performance over Epochs')
plt.xlabel('Epochs')
plt.ylabel('Score')
plt.legend()
plt.savefig("test.png")
