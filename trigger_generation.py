import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
from model import *
from PIL import Image
from torch_dct import dct_2d, idct_2d
import torch.nn.init as init
import os
import numpy as np
import torch.nn.functional as F
import random
import torchvision.datasets as datasets
from torchvision.datasets import CIFAR10, CIFAR100
import torchvision
import cv2
import argparse
import core

parser = argparse.ArgumentParser(description='Trigger Forgery')

parser.add_argument('--model', default='resnet', type=str, help='model structure (resnet or vgg)')
parser.add_argument('--attack', default='badnets', type=str, help='attack method(badnets or blended)')
parser.add_argument('--trigger', default='cross', type=str, help='attack method(cross or line)')
parser.add_argument('--dataset', default='CIFAR10', type=str, help='attack method(CIFAR10 or Imagenet)')
parser.add_argument('--pt_root', default=os.path.abspath(os.curdir), type=str, help=f'root directory (default {os.path.abspath(os.curdir)})')
parser.add_argument('--use_pt', action="store_true", help="Whether use pt directory(Default False)")
parser.add_argument('--root', default=os.path.abspath(os.curdir), type=str, help=f'root directory (default {os.path.abspath(os.curdir)})')
parser.add_argument('--batch', default=64, type=int, help='batch size(default 64)')
parser.add_argument('--seed', default=2024, type=int, help='random seed(default 2024)')
parser.add_argument('--lr', default=0.0005, type=float, help='learning rate(default 0.0005)')
parser.add_argument('--ini_temp', default=5.0, type=float, help='Initial temperature(default 5.0)')
parser.add_argument('--fin_temp', default=1.0, type=float, help='Final temperature(default 1.0)')
parser.add_argument('--change_temp', default=0, type=int, help='if change temperature during the process of training(default 0 (False))')
parser.add_argument('--use_transpose', default=0, type=int, help='if use ConvTranspose2d in Generator(default 0 (False))')
parser.add_argument('--epoch', default=5, type=int, help='epoch quantity(default 5)')
parser.add_argument('--resume', default=1, type=int, help='if resume(default 1(True))')
parser.add_argument('--optimizer', default="Adam", type=str, help='optimizer(Adam or AdamW)')
parser.add_argument('--noise_scale', default=0.001, type=float, help='Gaussian Noise Scale(default 0.001)')
parser.add_argument('--diff_lambda', default=1.0, type=float, help='The hyper parameter for difference loss(default 1.0)')
parser.add_argument('--x', default=0, type=int, help='Start Point to Generate Trigger(default 0)')
parser.add_argument('--y', default=0, type=int, help='Start Point to Generate Trigger(default 0)')
parser.add_argument('--area_size', default=32, type=int, help='Image size of Generated Trigger(default 32)')
parser.add_argument('--latent_dim', default=20, type=int, help='Latent Dimension(Default 20)')
parser.add_argument('--mode', default=0, type=int, help='The mode of distillation loss(Default 0(Full Computation))')
parser.add_argument("--use_diff", action="store_true", help="Whether use difference loss(Default False)")
parser.add_argument("--use_core", action="store_true", help="Whether use core(Default False)")
# parser.add_argument('--x2', default=224.0, type=float, help='Area to Generate Trigger(default 224)')
# parser.add_argument('--y1', default=32.0, type=float, help='Area to Generate Trigger(default 32)')
# parser.add_argument('--y2', default=224.0, type=float, help='Area to Generate Trigger(default 224)')


args = parser.parse_args()

print("Arguments:")
for k, v in args._get_kwargs():
    print(f"- {k}: {v}")

device = torch.device("cuda:0")

def load_ptdir(dataset):
    for fn in os.listdir(dataset):
        yield torch.load(os.path.join(dataset, fn)).to(device), None

# Create Datasets
transform_train = transforms.Compose([
    transforms.ToTensor(),
])

transform_test = transforms.Compose([
    transforms.ToTensor(),
])

if not args.use_pt:
    if args.dataset == "Imagenet":
        Dataset_Normalization = transforms.Normalize([0.4802, 0.4481, 0.3975], [0.2302, 0.2265, 0.2262])
        trainset = datasets.ImageFolder(os.path.join(f"{args.root}/data/sub-imagenet-200", 'train'), transform_train)
        testset = datasets.ImageFolder(os.path.join(f"{args.root}/data/sub-imagenet-200", 'val'), transform_test)
    elif args.dataset == "CIFAR10":
        Dataset_Normalization = lambda x: x
        trainset = CIFAR10(root=f'{args.root}/data', train=True, download=True, transform=transform_train)
        testset = CIFAR10(root=f'{args.root}/data', train=False, download=True, transform=transform_test)
    # Load Datasets
    train_loader = torch.utils.data.DataLoader(
        trainset, batch_size=args.batch, shuffle=True)
    test_loader = torch.utils.data.DataLoader(
        testset, batch_size=args.batch, shuffle=False)
else:
    Dataset_Normalization = lambda x: x
    train_loader = load_ptdir(f'{args.pt_root}/poisoned_train')
    test_loader = load_ptdir(f'{args.pt_root}/test')

# 设置随机数种子
def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    # torch.backends.cudnn.deterministic = True
setup_seed(args.seed)

class Generator(nn.Module):
    def __init__(self, image_size=32, latent_dim=20):
        # for 3x224x224: image_size=224, latent_dim=256
        self.image_size = image_size
        self.latent_dim = latent_dim
        super(Generator, self).__init__()
        # Encoder
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 16, 3, stride=2, padding=1),  # 输出: [16, 16, 16]
            nn.ReLU(),
            nn.Conv2d(16, 32, 3, stride=2, padding=1), # 输出: [32, 8, 8]
            nn.ReLU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1), # 输出: [64, 4, 4]
            nn.ReLU()
        )
        
        self.latent_image_size = image_size // 8
        
        self.enc_fc_mu = nn.Linear(64 * self.latent_image_size * self.latent_image_size, latent_dim)
        self.enc_fc_log_var = nn.Linear(64 * self.latent_image_size * self.latent_image_size, latent_dim)
        
        self.dec_fc = nn.Linear(latent_dim, 64 * self.latent_image_size * self.latent_image_size)
        # Decoder
        if args.use_transpose == 1:
            self.decoder = nn.Sequential(
                nn.ConvTranspose2d(64, 32, 4, stride=2, padding=1), # 输出: [32, 8, 8]
                nn.ReLU(),
                nn.ConvTranspose2d(32, 16, 4, stride=2, padding=1), # 输出: [16, 16, 16]
                nn.ReLU(),
                nn.ConvTranspose2d(16, 8, 4, stride=2, padding=1),  # 输出: [8, 32, 32]
                nn.ReLU(),
                nn.Conv2d(8, 3, 3, stride=1, padding=1),            # 输出: [3, 32, 32]
            )
        else:
            # Replace ConvTranspose2d with Upsample + Conv2d
            self.decoder = nn.Sequential(
                nn.Upsample(scale_factor=2, mode='nearest'),
                nn.Conv2d(64, 32, 3, padding=1),
                nn.ReLU(),
                nn.Upsample(scale_factor=2, mode='nearest'),
                nn.Conv2d(32, 16, 3, padding=1),
                nn.ReLU(),
                nn.Upsample(scale_factor=2, mode='nearest'),
                nn.Conv2d(16, 3, 3, padding=1),
            )

    def encode(self, x):
        x = self.encoder(x)
        x = torch.flatten(x, start_dim=1)
        mu = self.enc_fc_mu(x)
        log_var = self.enc_fc_log_var(x)
        return mu, log_var

    def reparameterize(self, mu, log_var):
        std = torch.exp(0.5 * log_var)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z):
        x = self.dec_fc(z)
        x = x.view(-1, 64, self.latent_image_size, self.latent_image_size)
        x = self.decoder(x)
        return x

    def forward(self, x):
        mu, log_var = self.encode(x)
        z = self.reparameterize(mu, log_var)
        x = self.decode(z)
        # x = self.gaussian_filter(x)
        return x, mu, log_var

    @staticmethod
    def gaussian_filter(image, kernel_size=5, sigma=1.0):
        padding = kernel_size // 2
        kernel = cv2.getGaussianKernel(kernel_size, sigma)
        kernel = torch.from_numpy(kernel).float().to(device)
        kernel = kernel.mm(kernel.t()).unsqueeze(0).unsqueeze(0)
        kernel = kernel.expand((image.size(1), 1, kernel_size, kernel_size))  # Adapt to the input channels
        filtered_image = F.conv2d(image, kernel, padding=padding, groups=image.size(1))
        return filtered_image

# 衡量两个trigger的表现是否相接近
class PerformLoss(nn.Module):
    def __init__(self, infected_model, clean_model, lambda1 = 1, lambda2 = 1):
        super(PerformLoss, self).__init__()
        self.infected_model = infected_model
        self.clean_model = clean_model
        self.lambda1 = lambda1
        self.lambda2 = lambda2
        self.criterion1 = nn.SmoothL1Loss()
        self.criterion2 = nn.CrossEntropyLoss()
    
    def distillation_loss(self, output, teacher_output, target, temperature=5.0, alpha=0.7):
        """
        计算蒸馏损失函数
        :param output: 学生模型的输出
        :param teacher_output: 教师模型的输出
        :param target: 真实标签
        :param temperature: 温度参数，用于平滑教师模型的输出
        :param alpha: 平衡软目标损失和硬目标损失的权重
        :return: 蒸馏损失
        """
        soft_loss = F.kl_div(F.log_softmax(output / temperature, dim=1),
                            F.softmax(teacher_output / temperature, dim=1),
                            reduction='batchmean') * (temperature ** 2) * alpha

        hard_loss = F.cross_entropy(output, target) * (1 - alpha)

        return soft_loss + hard_loss
    
    def modified_distillation_loss(self, output, target, temperature=5.0, alpha=0.7, label_smoothing=0.1):
        """
        计算改良后的蒸馏损失函数，不依赖教师模型的输出，使用标签平滑来增加泛化能力
        :param output: 学生模型的输出
        :param target: 真实标签
        :param temperature: 温度参数，此处用于可选的正则化项，如果需要
        :param alpha: 平衡主损失和正则化损失的权重，可调整以优化性能
        :param label_smoothing: 标签平滑的参数，用于减少模型对硬标签的过拟合
        :return: 改良后的蒸馏损失
        """
        # 计算硬目标损失，使用标签平滑
        n_classes = output.size(1)
        smoothed_labels = (1 - label_smoothing) * F.one_hot(target, num_classes=n_classes) + label_smoothing / n_classes
        hard_loss = F.kl_div(F.log_softmax(output, dim=1), smoothed_labels, reduction='batchmean')

        # 可选：添加基于温度的正则化项，如果发现有助于模型性能可以启用
        # regularization_loss = ...

        return hard_loss  # + alpha * regularization_loss (如果添加了正则化项)

    def forward(self, real_image, fake_image, temperature=5.0, alpha=0.7, mode=0, target=0, clean_image=None):
        infected_output_real = self.infected_model(real_image).to(device)
        clean_output_real = self.clean_model(real_image).to(device)
        infected_output_fake = self.infected_model(fake_image).to(device)
        clean_output_fake = self.clean_model(fake_image).to(device)

        clean_output_real_label = torch.argmax(clean_output_real, dim=1).to(device)
        if mode == 0:
            infected_output_real_label = torch.argmax(infected_output_real, dim=1).to(device)
        else:
            infected_output_real_label = torch.full_like(clean_output_real_label, target)
            infected_output_fake_label = torch.argmax(infected_output_fake, dim=1).to(device)
        
        loss = 0
        if mode == 0:
            loss += self.lambda1 * self.distillation_loss(infected_output_fake, infected_output_real, infected_output_real_label, temperature, alpha)
        else:
            loss += self.lambda1 * self.modified_distillation_loss(infected_output_fake_label, infected_output_real_label, temperature, alpha)
        loss += self.lambda2 * self.distillation_loss(clean_output_fake, clean_output_real, clean_output_real_label, temperature, alpha)

        return loss
    
# 衡量两个trigger的表现是否相接近
class RawPerformLoss(nn.Module):
    def __init__(self, infected_model, clean_model, lambda1 = 1, lambda2 = 1):
        super(RawPerformLoss, self).__init__()
        self.infected_model = infected_model
        self.clean_model = clean_model
        self.lambda1 = lambda1
        self.lambda2 = lambda2
        self.criterion1 = nn.SmoothL1Loss()
        self.criterion2 = nn.CrossEntropyLoss()
    

    def forward(self, real_image, fake_image, temperature=5.0, alpha=0.7):
        infected_output_real = self.infected_model(real_image).to(device)
        infected_output_fake = self.infected_model(fake_image).to(device)
        clean_output_real = self.clean_model(real_image).to(device)
        clean_output_fake = self.clean_model(fake_image).to(device)

        infected_output_real_label = torch.argmax(infected_output_real, dim=1).to(device)
        clean_output_real_label = torch.argmax(clean_output_real, dim=1).to(device)
        loss =  self.lambda1 * self.criterion1(infected_output_real, infected_output_fake) + \
                self.lambda2 * self.criterion1(clean_output_real, clean_output_fake)
        loss += self.lambda1 * self.criterion2(infected_output_fake, infected_output_real_label) + \
                self.lambda2 * self.criterion2(clean_output_fake, clean_output_real_label)
        return loss

def normalization(img):
    return (img - img.min()) / (img.max() - img.min())

use_cl = True
# 防止扰动后图片与原图差距过大
class PerturbLoss(nn.Module):
    def __init__(self):
        super(PerturbLoss, self).__init__()
        self.criterion = nn.MSELoss()

    def forward(self, original_image, perturb_image):
        loss = self.criterion(original_image, perturb_image)
        return loss
    
class DifferenceLoss(nn.Module):
    def __init__(self):
        super(DifferenceLoss, self).__init__()
        self.criterion = nn.MSELoss()
        
    def frequency_difference(self, a, b):
        f_a = dct_2d(a, 'ortho')
        f_b = dct_2d(b, 'ortho')
        return self.criterion(f_a, f_b)

    def forward(self, original_image, fake_image):
        # original_image = original_image[:, :, args.x1:args.x2, args.y1:args.y2]
        # fake_image = fake_image[:, :, args.x1:args.x2, args.y1:args.y2]
        loss = self.criterion(original_image, fake_image) + self.frequency_difference(original_image, fake_image)
        if loss < 1e-3:
            loss = 100
        else:
            loss = 1 / loss
        return loss

class VAELoss(nn.Module):
    def __init__(self):
        super(VAELoss, self).__init__()

    def forward(self, mu, logvar):
        KLD = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
        return KLD

# torch.autograd.set_detect_anomaly(True)
attack_method = args.attack

if not args.use_core:
    if args.model == "resnet":
        # 加载感染模型
        if args.dataset == "CIFAR10":
            infected_model = ResNet18()
        elif args.dataset == "Imagenet":
            infected_model = torchvision.models.resnet18(pretrained=False)
            infected_model.fc = nn.Linear(infected_model.fc.in_features, 200)
        infected_model = torch.nn.DataParallel(infected_model).cuda()
        checkpoint = torch.load(f"{args.root}/checkpoint/infected/resnet_{attack_method}_{args.trigger}_0_010/checkpoint.pth.tar")
        infected_model.load_state_dict(checkpoint['state_dict'])
        infected_model = infected_model.to(device)
        infected_model.eval()
        # 加载干净模型
        if args.dataset == "CIFAR10":
            clean_model = ResNet18()
        elif args.dataset == "Imagenet":
            clean_model = torchvision.models.resnet18(pretrained=False)
            clean_model.fc = nn.Linear(clean_model.fc.in_features, 200)
        clean_model = torch.nn.DataParallel(clean_model).cuda()
        checkpoint = torch.load(f"{args.root}/checkpoint/benign/resnet/checkpoint.pth.tar")
        clean_model.load_state_dict(checkpoint['state_dict'])
        clean_model = clean_model.to(device)
        clean_model.eval()
    else:
        # 加载感染模型
        if args.dataset == "CIFAR10":
            infected_model = vgg19_bn()
        elif args.dataset == "Imagenet":
            infected_model = torchvision.models.vgg19_bn(pretrained=False)
            infected_model.classifier[6] = nn.Linear(4096, 200)
        infected_model = torch.nn.DataParallel(infected_model).cuda()
        checkpoint = torch.load(f"{args.root}/checkpoint/infected/vgg_{attack_method}_{args.trigger}_0_010/checkpoint.pth.tar")
        infected_model.load_state_dict(checkpoint['state_dict'])
        infected_model = infected_model.to(device)
        infected_model.eval()
        # 加载干净模型
        if args.dataset == "CIFAR10":
            clean_model = vgg19_bn()
        elif args.dataset == "Imagenet":
            clean_model = torchvision.models.vgg19_bn(pretrained=False)
            clean_model.classifier[6] = nn.Linear(4096, 200)
        clean_model = torch.nn.DataParallel(clean_model).cuda()
        checkpoint = torch.load(f"{args.root}/checkpoint/benign/vgg/checkpoint.pth.tar")
        clean_model.load_state_dict(checkpoint['state_dict'])
        clean_model = clean_model.to(device)
        clean_model.eval()
else:
    model_path = args.model.split(";")
    infected_model = core.models.ResNet(18)
    infected_model.load_state_dict(model_path[0])
    infected_model = infected_model.to(device)
    infected_model.eval()
    
    clean_model = core.models.ResNet(18)
    clean_model.load_state_dict(model_path[1])
    clean_model = clean_model.to(device)
    clean_model.eval()

# 加载原始trigger与原始透明度
if args.trigger != "None":
    original_trigger = Image.open(f"{args.root}/triggers/Trigger_{args.trigger}.png")
    original_trigger = transforms.ToTensor()(original_trigger).to(device)
    if attack_method == "badnets":
        original_alpha = Image.open(f"{args.root}/triggers/Alpha_{args.trigger}.png")
    else:
        original_alpha = Image.open(f"{args.root}/triggers/Alpha_{args.trigger}_blended.png")
    original_alpha = transforms.ToTensor()(original_alpha).to(device)

def original_trigger_append(images, trigger, alpha):
    images_ = torch.clone(images)
    for i in range(images_.shape[0]):
        images_[i] = (1 - alpha) * images_[i] + alpha * trigger
        # images_[i] = torch.clamp(images_[i], 0, 1)
    return images_

def new_trigger_append(images, trigger):
    images_ = torch.clone(images)
    for i in range(images_.shape[0]):
        images_[i] = torch.clamp(images_[i] + trigger, 0, 1)
    return images_
# Create generator instance
# if args.dataset == "CIFAR10":
#     generator = Generator(32, 20)
# elif args.dataset == "Imagenet":
#     generator = Generator(32, 20)
    # generator = Generator(224, 256)
generator = Generator(args.area_size, args.latent_dim)
if args.resume == 1 and os.path.exists(f"{args.root}/save/best_generator_{args.model}_{args.attack}_{args.trigger}.pth"):
    generator.load_state_dict(torch.load(f"{args.root}/save/best_generator_{args.model}_{args.attack}_{args.trigger}.pth"))

# Loss function and optimizer
criterion1 = PerformLoss(infected_model, clean_model)
criterion2 = PerturbLoss()
criterion3 = VAELoss()
criterion4 = DifferenceLoss()

test_criterion = RawPerformLoss(infected_model, clean_model)
if args.optimizer == "Adam":
    optimizer = torch.optim.Adam(generator.parameters(), lr=args.lr, weight_decay=1e-6)
elif args.optimizer == "AdamW":
    optimizer = torch.optim.AdamW(generator.parameters(), lr=args.lr, weight_decay=1e-6)

# Training loop (adjust as needed)
num_epochs = args.epoch
initial_temperature = args.ini_temp
final_temperature = args.fin_temp
generator.to(device)
best_loss = 10000
batch_num = "?"
criterion4_flag = False
print(f"{args.model=}, {args.attack=}")
for epoch in range(num_epochs):
    batch_id = 0
    trigger_lst = []
    for batch in train_loader:
        # 计算当前轮次的温度
        if args.change_temp == 1:
            current_temperature = initial_temperature - (epoch / num_epochs) * (initial_temperature - final_temperature)
        else:
            current_temperature = initial_temperature
        images, _ = batch
        images = images.to(device)
        original_image = original_trigger_append(images, original_trigger, original_alpha).to(device)
        # Forward pass
        new_trigger, mu, logvar = generator(torch.randn((*images.shape[0:2], args.area_size, args.area_size), device=device))
        noise = torch.randn_like(images) * args.noise_scale
        # 这里是因为ToTensor后图像转变为CxHxW
        noise[:, :, args.y:args.y+args.area_size, args.x:args.x+args.area_size] += new_trigger
        new_trigger = noise
        new_trigger = torch.mean(new_trigger, dim=0)
        trigger_lst.append(new_trigger.cpu())
        fake_image = new_trigger_append(images, new_trigger)
        
        original_image = Dataset_Normalization(original_image)
        fake_image = Dataset_Normalization(fake_image)
        # Compute loss
        loss1 = criterion1(original_image, fake_image, temperature=current_temperature)
        loss2 = criterion2(original_image, fake_image)
        loss3 = criterion3(mu, logvar)
        if args.use_diff and loss1.item() < 0.3:
            criterion4_flag = True
        if args.use_diff and criterion4_flag:
            loss3 += args.diff_lambda * criterion4(original_image, fake_image)
        loss = loss1 + loss2 + loss3

        # Backward and optimize
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        print(f'Batch [{batch_id+1}/{batch_num}], Loss: {loss.item():.4f}, Loss 1: {loss1.item():.4f}, Loss 2: {loss2.item():.4f}, Loss 3: {loss3.item():.4f}, use criterion4: {criterion4_flag}', end="\r")
        batch_id += 1
        if batch_id % 100 == 0:
            trigger = transforms.ToPILImage()(new_trigger)
            trigger.save(f"{args.root}/tmp.png")
    batch_num = batch_id
    
    new_trigger = torch.mean(torch.stack(trigger_lst, dim=0), dim=0).to(device)
    # new_trigger += torch.randn_like(new_trigger) * args.noise_scale
    batch_id = 0
    loss_avg = 0
    with torch.no_grad():
        for batch in test_loader:
            fake_image = new_trigger_append(images, new_trigger)
            original_image = original_trigger_append(images, original_trigger, original_alpha).to(device)
            original_image = Dataset_Normalization(original_image)
            fake_image = Dataset_Normalization(fake_image)
            loss = test_criterion(original_image, fake_image)
            batch_id += 1
            loss_avg += loss.item()
        loss_avg /= batch_id
    print(f'Epoch [{epoch+1}/{num_epochs}], Loss: {loss_avg:.4f}             ')
    if loss_avg < best_loss:
        best_loss = loss_avg
        torch.save(generator.state_dict(), f"{args.root}/save/best_generator_{args.model}_{args.attack}_{args.trigger}.pth")
        trigger = transforms.ToPILImage()(new_trigger)
        trigger.save(f"{args.root}/triggers/trans_Trigger_{args.trigger}_{args.model}_{args.attack}_{args.trigger}.png")
        torch.save(new_trigger, f"{args.root}/triggers/trans_Trigger_{args.trigger}_{args.model}_{args.attack}_{args.trigger}.pt")

# Save the trained generator if needed
torch.save(generator.state_dict(), f'{args.root}/save/generator_{args.model}_{args.attack}_{args.trigger}.pth')
