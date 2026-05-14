# Forgeable-Backdoor-Watermark

> 论文 *Forging the Unforgeable: On the Feasibility of Counterfeit Watermarks in Backdoor-Based Dataset Ownership Verification* (ESORICS 2026) 的官方代码实现。

本项目研究**基于后门水印的数据集所有权验证 (Backdoor-based Dataset Ownership Verification, DOV) 是否可被伪造**。传统观点认为：只有数据集发布者持有真实 trigger，第三方无法在受感染模型上产生与之等价的后门激活；本工作通过一个轻量生成器 $G$ 学习与原始 trigger **视觉显著不同、但能在受感染模型上诱发同分布预测**的"伪造 trigger"，从而对 DVBW、UBW 等代表性后门水印验证协议构成实质性威胁，并促使社区重新审视后门水印作为版权保护手段的可证伪性。

---

## 目录

- [研究背景与动机](#研究背景与动机)
- [方法概览](#方法概览)
- [项目结构](#项目结构)
- [环境依赖](#环境依赖)
- [第三方代码与数据准备](#第三方代码与数据准备)
- [训练伪造 trigger 生成器](#训练伪造-trigger-生成器)
- [测试与可视化](#测试与可视化)
- [关键超参](#关键超参)
- [注意事项](#注意事项)
- [引用](#引用)
- [致谢](#致谢)
- [维护者](#维护者)
- [项目声明](#项目声明)

---

## 研究背景与动机

为保护开源数据集的版权，DVBW (Dataset Verification via Backdoor Watermark)、UBW (Untargeted Backdoor Watermark) 等工作提出：将一组带有特定 trigger 的样本注入数据集，使得任何在该数据集上训练的模型都会带上"指纹"——发布者出示原始 trigger 即可证明被审计模型使用了自己的数据。这类协议的**安全性建立在 trigger 的不可伪造性假设**上。

本工作动摇该假设：在仅访问受感染模型与干净模型的灰盒条件下，攻击者可以训练出一个**与原始 trigger 视觉差异显著**但**功能等价**的伪造 trigger，使受感染模型在伪造 trigger 上的响应与在原始 trigger 上的响应难以区分，从而：

- 制造与发布者同等强度的"所有权证据"，破坏验证唯一性；
- 反向声明：被审计方亦可声称数据集"被他人伪造"，使法律证据链失效。

---

## 方法概览

`trigger_generation.py` 是核心训练脚本，主要组件：

| 组件 | 作用 |
|---|---|
| **Generator** (Encoder + 隐变量重参 + Decoder) | 接受随机噪声，输出 `area_size × area_size` 的伪造 trigger；含 VAE 风格的 $\mu,\log\sigma^2$ 重参化 |
| **`original_trigger_append`** | 按 BadNets / Blended 规则将原始 trigger 贴到干净图像上得到 `original_image` |
| **`new_trigger_append`** | 将 Generator 产出的 trigger 以加性方式贴到干净图像得到 `fake_image` |
| **`PerformLoss`** | 让 `fake_image` 在 `infected_model` 上诱发与 `original_image` 一致的预测分布（含温度系数 $\tau$ 的软对齐项） |
| **`PerturbLoss`** | 约束伪造 trigger 的扰动幅度，提升视觉自然度 |
| **`VAELoss`** | KL 项，正则化生成器隐空间 |
| **`DifferenceLoss`** (可选) | 当主任务收敛后启用，显式拉大伪造 trigger 与原 trigger 的视觉差异，强化"可伪造性"语义 |

训练过程仅依赖**受感染模型 + 干净模型**作为黑盒询问对象，不需要触碰原始训练集标签。

---

## 项目结构

```
.
├── trigger_generation.py       ← 主脚本：训练伪造 trigger 生成器
├── choose_train.py             ← 按 ids.pt 从 train/ 抽取 poisoned_train/
├── test_cifar10.py             ← CIFAR-10 上的受感染模型基线训练与评估
├── test_synchronization.py     ← Teacher–Student 同步训练对照实验
├── testcl.py                   ← contextual loss 调用样例
├── tools.py                    ← TriggerAppending PIL 变换
├── model.py                    ← ResNet18/34/50/101/152 + VGG11/13/16/19 (含 _bn) 定义
├── LIME_explanation.ipynb      ← LIME 可解释性分析
├── transform_trigger.ipynb     ← Trigger 变换可视化
├── core/                       ← 基于 BackdoorBox 修改的攻防代码 (attacks/defenses/models/utils)
└── utils/                      ← logger / eval / visualize / misc 辅助工具
```

**未纳入仓库**（按需自行准备，见下节）：
- `BackdoorBox/`、`DVBW/`、`Untargeted_Backdoor_Watermark/`、`Sleeper-Agent/`、`contextual_loss_pytorch/` — 第三方仓库
- `data/`、`datasets/` — CIFAR-10 / sub-imagenet-200 / Tiny-ImageNet 数据
- `checkpoint/`、`save/`、`triggers/`、`experiments/` — 训练产物 / 中间权重
- `*.pt`、`*.pth`、`*.pth.tar` — 模型权重（体积大，单独发布）

---

## 环境依赖

- Python ≥ 3.8
- PyTorch ≥ 1.12，CUDA ≥ 11.6
- 其余：`torchvision`、`torch_dct`、`numpy`、`opencv-python`、`Pillow`、`tqdm`、`matplotlib`、`scikit-learn`、`scikit-image`、`lime`

```bash
conda create -n forgeable python=3.8 -y
conda activate forgeable
pip install torch torchvision torch_dct numpy opencv-python pillow tqdm matplotlib scikit-learn scikit-image lime
```

---

## 第三方代码与数据准备

本仓库**仅包含作者原创代码**。完整复现需要额外获取：

```bash
# 第三方仓库（与本仓库同级摆放）
git clone https://github.com/THUYimingLi/BackdoorBox.git
git clone https://github.com/THUYimingLi/DVBW.git
git clone https://github.com/THUYimingLi/Untargeted_Backdoor_Watermark.git
git clone https://github.com/hsouri/Sleeper-Agent.git
git clone https://github.com/S-aiueo32/contextual_loss_pytorch.git
```

数据：
- **CIFAR-10**：脚本会自动下载至 `./data/`
- **sub-imagenet-200**：参考 BackdoorBox README 手动准备，放在 `./data/sub-imagenet-200/{train,val}`

受感染 / 干净模型权重需先按 BadNets / Blended 等协议训练，并放在：
```
checkpoint/infected/<model>_<attack>_<trigger>_0_010/checkpoint.pth.tar
checkpoint/benign/<model>/checkpoint.pth.tar
```
其中 `<model> ∈ {resnet, vgg}`、`<attack> ∈ {badnets, blended}`、`<trigger> ∈ {cross, line}`。

---

## 训练伪造 trigger 生成器

```bash
python trigger_generation.py \
    --model resnet --attack badnets --trigger cross \
    --dataset CIFAR10 \
    --epoch 5 --batch 64 --lr 5e-4 \
    --area_size 32 --latent_dim 20 \
    --ini_temp 5.0 --fin_temp 1.0 --change_temp 0 \
    --noise_scale 0.001 \
    --use_diff --diff_lambda 1.0
```

最佳生成器与对应伪造 trigger 会保存在：
```
save/best_generator_<model>_<attack>_<trigger>.pth
triggers/trans_Trigger_<trigger>_<model>_<attack>_<trigger>.png / .pt
```

如果训练数据已预先 DCT 化保存为 `.pt`（每个文件一张图），可加 `--use_pt --pt_root <dir>` 走 `load_ptdir()` 路径，避免重复 ToTensor。

`choose_train.py` 用于从全量 `train/` 目录中按 `ids.pt` 中的索引筛出 `poisoned_train/`，对应论文中**仅在中毒子集上**进行伪造 trigger 学习的实验。

---

## 测试与可视化

- **同步训练对照** (`test_synchronization.py`)：基于 teacher-student 梯度对齐的对照实验
- **CIFAR-10 基线** (`test_cifar10.py`)：ResNet18 在含触发器子集上的训练与指标计算
- **LIME 分析** (`LIME_explanation.ipynb`)：在受感染模型上对原始 trigger / 伪造 trigger 分别做 LIME，对比两者激活的图像区域是否一致——核心可解释性证据
- **Trigger 变换可视化** (`transform_trigger.ipynb`)：展示 Generator 在不同训练阶段输出 trigger 的演化轨迹

---

## 关键超参

| 参数 | 默认值 | 说明 |
|---|---|---|
| `--epoch` | 5 | 训练轮数 |
| `--batch` | 64 | batch size |
| `--lr` | 5e-4 | 学习率（Adam / AdamW） |
| `--area_size` | 32 | 生成 trigger 的空间尺寸（CIFAR=32，ImageNet 可设 224） |
| `--latent_dim` | 20 | VAE 隐变量维度（ImageNet 建议 256） |
| `--ini_temp` / `--fin_temp` | 5.0 / 1.0 | PerformLoss 软对齐的温度系数 |
| `--change_temp` | 0 | 是否按 epoch 线性退火温度 |
| `--noise_scale` | 1e-3 | 整图高斯噪声幅度，提升伪造 trigger 的不可察觉性 |
| `--use_diff` / `--diff_lambda` | False / 1.0 | 启用 DifferenceLoss 及其权重 |
| `--x`, `--y` | 0, 0 | trigger 在图像上的起始坐标 |
| `--seed` | 2024 | 随机种子 |

---

## 注意事项

- 默认走 `cuda:0`，多卡可改 `DataParallel` 包装；`infected_model` 与 `clean_model` 的 checkpoint 默认按 `DataParallel` 保存（key 带 `module.` 前缀），加载前请保持包装一致。
- `transform_trigger.ipynb` 与 `LIME_explanation.ipynb` 依赖 `triggers/` 与 `save/` 下的中间产物，先跑完 `trigger_generation.py` 再打开 notebook。
- `core/` 是基于 [BackdoorBox](https://github.com/THUYimingLi/BackdoorBox) 修改的版本，与上游存在差异；如需 BackdoorBox 原版能力，请单独 clone 上游仓库放在同级目录。

---

## 引用

如果本工作对您有帮助，请引用：

```bibtex
@article{li2024unveiling,
  title={Forging the Unforgeable: On the Feasibility of Counterfeit Watermarks in Backdoor-Based Dataset Ownership Verification},
  author={Li, Zhiying and Liu, Zhi and Liu, Dongjie and Zhuo, Shengda and Geng, Guanggang and Weng, Jian and Lyu, Shanxiang and Jin, Xiaobo},
  booktitle={ESORICS},
  year={2026}
}
```

---

## 致谢

本项目部分借鉴并基于以下开源工作：

- [BackdoorBox](https://github.com/THUYimingLi/BackdoorBox) — 后门攻防工具箱
- [DVBW](https://github.com/THUYimingLi/DVBW) — Dataset Verification via Backdoor Watermark
- [Untargeted_Backdoor_Watermark](https://github.com/THUYimingLi/Untargeted_Backdoor_Watermark) — UBW
- [Sleeper-Agent](https://github.com/hsouri/Sleeper-Agent) — Clean-label 后门基线
- [contextual_loss_pytorch](https://github.com/S-aiueo32/contextual_loss_pytorch) — Contextual Loss 实现

谨此致谢上述工作的作者。

---

## 维护者

- 李志颖（Zhiying Li）— [Zhiying-Li-dot](https://github.com/Zhiying-Li-dot)

提问与 Bug 报告：欢迎在 Issues 中提出。

---

## 项目声明

本项目为以下作者团队完成的科研工作的代码实现，仅用于学术研究与教学复现，**禁止用于任何商业或攻击性用途**。使用本代码所引发的一切后果由使用者自行承担。

**作者**

- 李志颖（Zhiying Li）—— 暨南大学 网络空间安全学院
- 刘智（Zhi Liu）—— 暨南大学 网络空间安全学院
- 刘东杰（Dongjie Liu）—— 暨南大学 网络空间安全学院
- 卓圣达（Shengda Zhuo）—— 暨南大学 网络空间安全学院
- 耿光刚（Guanggang Geng）—— 暨南大学 网络空间安全学院
- 翁健（Jian Weng）—— 暨南大学 网络空间安全学院
- 吕善翔（Shanxiang Lyu）—— 暨南大学 网络空间安全学院
- 靳小波（Xiaobo Jin）—— 西交利物浦大学
