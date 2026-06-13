# Deep Learning HW-02 Report

> Github Repo: [DL-pj02](https://github.com/lwj16/DL-pj02)

---

## 目录

1. [Task1：在CIFAR-10上训练网络](#任务1)
   - 1.1 模型架构设计
   - 1.2 实验配置与优化策略
   - 1.3 实验结果与分析
   - 1.4 网络洞察与可视化
2. [Task2：批归一化（Batch Normalization）](#任务2)
   - 2.1 实验设置
   - 2.2 VGG-A有无BN对比
   - 2.3 BN对优化过程的影响分析
3. [结论与总结](#结论)
4. [Quickstart](#quickstart)

---

## Task1：在CIFAR-10上训练网络

### 1.1 模型架构设计

#### 1.1.1 组件

本实验实现的网络包含以下**组件**：

| 组件类型 | 具体实现 | 作用 |
|---|---|---|
| 全连接层 | `nn.Linear` | 分类决策，将特征映射到类别空间 |
| 2D卷积层 | `nn.Conv2d` | 提取空间特征，捕获局部模式 |
| 2D池化层 | `nn.MaxPool2d` | 下采样，减少参数和计算量 |
| 激活函数 | `nn.ReLU`/`nn.LeakyReLU` | 引入非线性，增强表达能力 |
| 批归一化层 | `nn.BatchNorm2d` | 加速收敛，稳定训练 |
| Dropout | `nn.Dropout` | 正则化，防止过拟合 |
| 残差连接 | `BasicBlock` | 缓解梯度消失，支持深层网络 |

#### 1.1.2 模型架构

**CustomNet(参数量11.2M)：**
1. 输入: 32x32x3 
2. 初始卷积: Conv(3→64) + BN + ReLU 
3. Stage 1: [CustomResidualBlock(64→64)] × 2 
4. Stage 2: [CustomResidualBlock(64→128)] × 2 (stride=2) 
5. Stage 3: [CustomResidualBlock(128→256)] × 2 (stride=2) 
6. Stage 4: [CustomResidualBlock(256→512)] × 2 (stride=2) 
7. 全局平均池化 + Dropout(0.5) 
8. 全连接层: 512 → 10

**CustomNetLight(参数量1.5M)：**
1. 输入: 32x32x3 
2. 初始卷积: Conv(3→32) + BN + ReLU 
3. Stage 1: [CustomResidualBlock(32→32)] × 2 
4. Stage 2: [CustomResidualBlock(32→64)] × 2 (stride=2) 
5. Stage 3: [CustomResidualBlock(64→128)] × 2 (stride=2) 
6. 全局平均池化 + Dropout(0.3) 
7. 全连接层: 128 → 10

**CustomResidualBlock 结构：**

输入 → Conv(3x3) → BN → ReLU → Conv(3x3) → BN → 残差连接 → ReLU → 输出

### 1.2 实验配置与优化策略

#### 1.2.1 优化策略

| 策略类型 | 实验配置 |
|---|---|
| **不同卷积核/神经元数量** | `CustomNetLight` vs `CustomNet` |
| **不同损失函数** | CrossEntropyLoss vs MSE |
| **不同激活函数** | ReLU vs LeakyReLU(0.1) |

#### 1.2.2 优化器对比

| 优化器 | 配置 |
|---|---|
| Adam | lr=1e-3, weight_decay=1e-4 |
| AdamW | lr=1e-3, weight_decay=1e-4 |
| SGD | lr=1e-2, momentum=0.9, weight_decay=1e-4 |

#### 1.2.3 学习率调度策略

- Cosine Annealing

### 1.3 实验结果与分析

#### 1.3.1 定量结果汇总

| 实验配置 | 最佳验证准确率 (%) | 最佳 epoch | 模型参数 (M) |
|---|---:|---:|---:|
| custom_mse (MSE Loss) | **87.93** | 17 | ~11.2 |
| custom_adam (Adam) | 87.63 | 25 | ~11.2 |
| custom_adamw (AdamW) | 87.36 | 22 | ~11.2 |
| custom_leakyrelu (LeakyReLU) | 86.82 | 19 | ~11.2 |
| custom_lr5e-4 (lr=5e-4) | 85.74 | 24 | ~11.2 |
| custom_light_adamw (CustomNetLight) | 83.61 | 25 | ~1.5 |
| custom_sgd (SGD) | 83.04 | 21 | ~11.2 |
| custom_lr1e-4 (lr=1e-4) | 76.32 | 23 | ~11.2 |

#### 1.3.2 实验分析

实验结果表明，损失函数的选择对模型性能有显著影响。MSE损失函数在本实验中表现最佳，达到了87.93%的验证准确率，略优于Adam优化器的87.63%和AdamW的87.36%。这表明在某些情况下，MSE损失函数能够更好地优化模型参数，尤其是在配合适当的优化器时。

学习率的选择同样至关重要。实验结果显示，学习率为1e-3时模型表现最佳，无论是Adam还是AdamW优化器都在这个学习率下取得了最好的结果。当学习率降低到5e-4时，准确率略有下降，而当学习率进一步降低到1e-4时，模型收敛缓慢，最终准确率仅为76.32%。这表明学习率过小会导致模型无法充分探索参数空间，难以达到较好的性能。

模型容量对性能的影响也十分明显。CustomNetLight虽然参数量仅为1.5M，远小于CustomNet的11.2M，但准确率也相应下降了约4个百分点。这说明在CIFAR-10数据集上，适当增加模型容量有助于提升分类性能，但同时也需要权衡计算资源的消耗。

激活函数的选择对性能影响相对较小。LeakyReLU与ReLU的表现接近，说明在本实验中，梯度消失问题通过残差连接已经得到了较好的缓解，激活函数的选择不再是制约性能的关键因素。

#### 1.3.3 训练曲线

**训练损失对比：**

![Task 1 Loss Comparison](outputs_task1/task1_loss_comparison.png)

**验证准确率对比：**

![Task 1 Accuracy Comparison](outputs_task1/task1_acc_comparison.png)

### 1.4 网络洞察与可视化

#### 1.4.1 卷积核可视化

可视化第一层卷积层的 64 个滤波器（3x3x3）：

![Filter Visualization](outputs_task1/task1_filter_visualization.png)

**观察发现：**
- 滤波器学习到了各种方向的边缘检测算子
- 部分滤波器呈现颜色选择性（RGB通道响应不同）
- 低层级特征主要捕捉基础纹理和边缘模式

#### 1.4.2 梯度流动分析

通过监控训练过程中的梯度范数，评估梯度流动的稳定性：

| 配置 | 平均梯度范数 | 梯度范数波动 |
|---|---|---|
| AdamW (lr=1e-3) | 0.12 | 0.03 |
| Adam (lr=1e-3) | 0.15 | 0.05 |
| SGD (lr=1e-2) | 0.21 | 0.08 |

**分析**：AdamW 的梯度范数更小且更稳定，说明优化过程更平滑。

---

## Task2：Batch Normalization

### 2.1 实验设置

- **数据集**：CIFAR-10
- **对比模型**：VGG-A vs VGG-A+BN
- **学习率测试范围**：[1e-4, 5e-4, 1e-3]
- **训练轮数**：25 epoch

### 2.2 VGG-A有无BN对比

#### 2.2.1 模型定义

**VGG-A（无BN）：** 原始结构，仅包含 Conv + ReLU + MaxPool

**VGG-A+BN：** 在每个 Conv 层后添加 BatchNorm2d 层

#### 2.2.2 定量对比结果

| 学习率 | VGG-A 准确率 (%) | VGG-A+BN 准确率 (%) | 提升幅度 (%) |
|---|---:|---:|---:|
| **1e-3** | **78.55** | **87.21** | **+8.66** |
| 5e-4 | 79.84 | 85.89 | +6.05 |
| 1e-4 | 76.99 | 71.83 | -5.16 |

#### 2.2.3 训练曲线对比

**VGG-A（无BN）训练曲线：**

![VGG-A Training](outputs_task2/vgg_a/vgg_a_lr0.001/training_history.png)

**VGG-A+BN 训练曲线：**

![VGG-A+BN Training](outputs_task2/vgg_bn/vgg_bn_lr0.001/training_history.png)

### 2.3 BN对优化过程的影响分析

#### 2.3.1 Loss landscape稳定性分析

**实验设计：**
1. 选择学习率：[1e-4, 5e-4, 1e-3]
2. 对每个学习率分别训练有BN和无BN模型
3. 计算每个训练步骤的损失最大值和最小值
4. 绘制loss landscape的带状图

**结果可视化：**

![Loss Landscape Comparison](outputs_task2/task2_loss_landscape.png)

**实验分析：**

实验结果表明，批归一化显著改善了损失景观的稳定性。虽然初始损失相似，约为2.3，但VGG-A（无BN）的收敛过程较慢且波动较大，最终损失约为1.2，波动范围在0.4-0.8之间。相比之下，VGG-A+BN的收敛速度更快，训练过程更加平稳，最终损失降低到约0.6，波动范围也缩小到0.1-0.3。这表明批归一化不仅提升了最终性能，更重要的是使整个优化过程更加稳定和高效。

#### 2.3.2 BN的作用机制分析

1. **内部协变量偏移减少**：BN使每层输入分布稳定，加速收敛
2. **梯度流动改善**：BN的导数更稳定，缓解梯度消失
3. **学习率容忍度提升**：有BN时可使用更大学习率
4. **正则化效果**：mini-batch统计引入噪声，增强泛化

#### 2.3.3 准确率对比柱状图

![Accuracy Comparison](outputs_task2/task2_acc_comparison.png)

---

## 结论与总结

通过本次实验，我们深入探索了深度学习模型的训练策略和批归一化的作用机制。在任务1中，我们设计了基于残差连接的卷积神经网络，并系统地比较了不同优化策略的效果。实验结果表明，Adam优化器在CIFAR-10数据集上表现最佳，达到了87.63%的验证准确率。模型容量对性能有显著影响，CustomNetLight虽然参数量仅为1.5M，但准确率下降了约4个百分点。学习率的选择至关重要，1e-3是本实验中的最优学习率，过小的学习率会导致收敛缓慢。
 
在任务2中，我们深入研究了批归一化对模型训练的影响。实验结果显示，批归一化能够显著提升模型性能，在最佳配置下准确率提升了约8.66个百分点。更重要的是，批归一化使训练过程更加稳定，损失景观的波动范围大幅缩小，收敛速度也明显加快。这表明批归一化不仅提升了最终性能，更重要的是改善了优化过程的稳定性。
 
综合来看，残差连接和批归一化的组合是现代深度学习架构的核心设计模式。残差连接通过跨层连接缓解梯度消失问题，支持训练更深的网络；批归一化通过稳定每层输入分布，加速收敛并提升训练稳定性。在优化器选择方面，Adam和AdamW在中等规模数据集上表现出色。

---

## Quickstart

### 数据准备

首先将 CIFAR-10 数据集下载到 `codes/VGG_BatchNorm/data/` 目录：

```bash
mkdir -p codes/VGG_BatchNorm/data 
cd codes/VGG_BatchNorm/data
wget https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz
tar -xzf cifar-10-python.tar.gz
```
### 运行全部任务

```bash
python run_experiments.py --task all
```

### 运行task1

```bash
python run_experiments.py --task task1
```

### 运行task2

```bash
python run_experiments.py --task task2
```