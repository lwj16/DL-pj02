import os
import numpy as np
import torch
from torch import nn
from torch.optim import Adam, SGD, RMSprop, AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, StepLR
from models.vgg import VGG_A_BatchNorm, VGG_A
from models.vgg import CustomNet, CustomNetLight
from data.loaders import get_cifar_loader
from tqdm import tqdm
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# reuse utility functions

def set_random_seeds(seed_value=0, device='cpu'):
    import random
    np.random.seed(seed_value)
    torch.manual_seed(seed_value)
    random.seed(seed_value)
    if device != 'cpu':
        torch.cuda.manual_seed(seed_value)
        torch.cuda.manual_seed_all(seed_value)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def get_accuracy(model, loader, device):
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for X, y in loader:
            X = X.to(device)
            y = y.to(device)
            out = model(X)
            preds = out.argmax(dim=1)
            correct += (preds == y).sum().item()
            total += y.size(0)
    return 100.0 * correct / total if total > 0 else 0.0


def replace_activation(model: nn.Module, act_type: str):
    for name, module in model.named_children():
        if isinstance(module, nn.ReLU) and act_type == 'leaky':
            setattr(model, name, nn.LeakyReLU(negative_slope=0.1, inplace=True))
        else:
            replace_activation(module, act_type)


def train_model(config, epochs=20, device=None, out_dir='outputs'):
    os.makedirs(out_dir, exist_ok=True)
    device = device or (torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu'))
    train_loader = get_cifar_loader(train=True)
    val_loader = get_cifar_loader(train=False)

    # instantiate model
    if config['model'] == 'custom':
        model = CustomNet()
    elif config['model'] == 'custom_light':
        model = CustomNetLight()
    elif config['model'] == 'vgg_a':
        model = VGG_A()
    elif config['model'] == 'vgg_bn':
        model = VGG_A_BatchNorm()
    else:
        model = CustomNet()

    if config.get('activation','relu')=='leaky':
        replace_activation(model, 'leaky')

    model.to(device)

    # loss function selection
    loss_type = config.get('loss', 'cross_entropy')
    if loss_type == 'cross_entropy':
        loss_fn = nn.CrossEntropyLoss()
    elif loss_type == 'mse':
        loss_fn = nn.MSELoss()
    else:
        loss_fn = nn.CrossEntropyLoss()

    # optimizer
    opt_name = config.get('optimizer','adam')
    lr = config.get('lr', 1e-3)
    weight_decay = config.get('weight_decay', 0)
    momentum = config.get('momentum', 0.9)
    nesterov = config.get('nesterov', False)
    
    if opt_name=='sgd':
        optimizer = SGD(model.parameters(), lr=lr, momentum=momentum, weight_decay=weight_decay, nesterov=nesterov)
    elif opt_name=='adam':
        optimizer = Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    elif opt_name=='adamw':
        optimizer = AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    elif opt_name=='rmsprop':
        optimizer = RMSprop(model.parameters(), lr=lr, weight_decay=weight_decay)
    else:
        optimizer = Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    # learning rate scheduler
    scheduler_type = config.get('scheduler', 'cosine')
    scheduler = None
    
    if scheduler_type == 'cosine':
        scheduler = CosineAnnealingLR(optimizer, T_max=epochs)
    elif scheduler_type == 'step':
        scheduler = StepLR(optimizer, step_size=30, gamma=0.1)
    elif scheduler_type == 'none':
        scheduler = None
    else:
        scheduler = CosineAnnealingLR(optimizer, T_max=epochs)

    loss_curve = []
    val_acc_curve = []
    grads = []
    best_acc = 0.0

    for epoch in range(epochs):
        model.train()
        epoch_losses = []
        for X, y in train_loader:
            X = X.to(device)
            y = y.to(device)
            optimizer.zero_grad()
            out = model(X)
            if loss_type == 'mse':
                # MSE loss requires one-hot encoded labels
                y_onehot = torch.nn.functional.one_hot(y, num_classes=out.size(1)).float()
                loss = loss_fn(out, y_onehot)
            else:
                loss = loss_fn(out, y)
            loss.backward()
            optimizer.step()
            epoch_losses.append(loss.item())
        
        # Update learning rate
        if scheduler is not None:
            scheduler.step()
        
        avg_loss = float(np.mean(epoch_losses)) if len(epoch_losses)>0 else float('nan')
        loss_curve.append(avg_loss)

        val_acc = get_accuracy(model, val_loader, device)
        val_acc_curve.append(val_acc)
        
        # Track best accuracy
        if val_acc > best_acc:
            best_acc = val_acc

        # simple grad norm
        total_norm = 0.0
        cnt = 0
        for p in model.parameters():
            if p.grad is not None:
                total_norm += p.grad.data.norm(2).item()**2
                cnt += 1
        grads.append(np.sqrt(total_norm) if cnt>0 else 0.0)

        lr_display = scheduler.get_last_lr()[0] if scheduler else lr
        print(f"[{config['name']}] Epoch {epoch+1}/{epochs}: loss={avg_loss:.4f}, val_acc={val_acc:.2f}%, best_acc={best_acc:.2f}%, lr={lr_display:.6f}")

    # save results
    cfg_dir = os.path.join(out_dir, config['name'])
    os.makedirs(cfg_dir, exist_ok=True)
    np.savetxt(os.path.join(cfg_dir,'loss.txt'), np.array(loss_curve), fmt='%.6f')
    np.savetxt(os.path.join(cfg_dir,'val_acc.txt'), np.array(val_acc_curve), fmt='%.6f')
    np.savetxt(os.path.join(cfg_dir,'grads.txt'), np.array(grads), fmt='%.6f')

    # save plot
    fig, ax = plt.subplots(figsize=(10,4))
    ax2 = ax.twinx()
    epochs_x = np.arange(1, len(loss_curve)+1)
    ax.plot(epochs_x, loss_curve, 'b-o', label='train loss')
    ax2.plot(epochs_x, val_acc_curve, 'r-s', label='val acc')
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Loss', color='b')
    ax2.set_ylabel('Val Acc (%)', color='r')
    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1+lines2, labels1+labels2, loc='upper right')
    fig.savefig(os.path.join(cfg_dir,'training_history.png'))
    plt.close(fig)

    return loss_curve, val_acc_curve


def visualize_filters(model, save_path='filter_visualization.png'):
    """Visualize the first convolutional layer filters."""
    first_conv = None
    for m in model.modules():
        if isinstance(m, nn.Conv2d):
            first_conv = m
            break
    
    if first_conv is None:
        print('No Conv2d layer found')
        return
    
    weights = first_conv.weight.data.cpu().numpy()
    num_filters = weights.shape[0]
    num_channels = weights.shape[1]
    
    # Normalize weights for visualization
    weights = (weights - weights.min()) / (weights.max() - weights.min() + 1e-8)
    
    # Create grid
    grid_size = int(np.ceil(np.sqrt(num_filters)))
    fig, axes = plt.subplots(grid_size, grid_size, figsize=(12, 12))
    
    for i in range(grid_size * grid_size):
        row = i // grid_size
        col = i % grid_size
        if i < num_filters:
            if num_channels == 3:
                img = np.transpose(weights[i], (1, 2, 0))
                axes[row, col].imshow(img)
            else:
                axes[row, col].imshow(weights[i, 0], cmap='gray')
        axes[row, col].axis('off')
    
    plt.suptitle('First Convolutional Layer Filters')
    plt.savefig(save_path)
    plt.close()
    print(f'Filter visualization saved to {save_path}')


def task1_run():
    """Task 1: Build a Network with various optimization strategies."""
    print('='*50)
    print('Running Task 1: Build a Network')
    print('='*50)
    
    OUT = 'outputs_task1'
    EPOCHS = 25
    set_random_seeds(2020, device='cuda' if torch.cuda.is_available() else 'cpu')
    
    # Experiment configurations for Task 1 - AdamW optimization
    experiments = [
        # 自定义模型 + AdamW
        {'name': 'custom_adamw', 'model': 'custom', 'optimizer': 'adamw', 'lr': 1e-3, 'weight_decay': 1e-4, 'scheduler': 'cosine'},
        {'name': 'custom_light_adamw', 'model': 'custom_light', 'optimizer': 'adamw', 'lr': 1e-3, 'weight_decay': 1e-4, 'scheduler': 'cosine'},
    
        # 不同学习率
        {'name': 'custom_lr5e-4', 'model': 'custom', 'optimizer': 'adamw', 'lr': 5e-4, 'weight_decay': 1e-4, 'scheduler': 'cosine'},
        {'name': 'custom_lr1e-4', 'model': 'custom', 'optimizer': 'adamw', 'lr': 1e-4, 'weight_decay': 1e-4, 'scheduler': 'cosine'},
    
        # 不同优化器
        {'name': 'custom_adam', 'model': 'custom', 'optimizer': 'adam', 'lr': 1e-3, 'weight_decay': 1e-4, 'scheduler': 'cosine'},
        {'name': 'custom_sgd', 'model': 'custom', 'optimizer': 'sgd', 'lr': 1e-2, 'momentum': 0.9, 'weight_decay': 1e-4, 'scheduler': 'cosine'},
    
        # 不同激活函数
        {'name': 'custom_leakyrelu', 'model': 'custom', 'optimizer': 'adamw', 'lr': 1e-3, 'weight_decay': 1e-4, 'scheduler': 'cosine', 'activation': 'leaky'},
        
        # 不同损失函数
        {'name': 'custom_mse', 'model': 'custom', 'optimizer': 'adamw', 'lr': 1e-3, 'weight_decay': 1e-4, 'scheduler': 'cosine', 'loss': 'mse'},
    ]
    
    all_results = {}
    for cfg in experiments:
        loss_c, acc_c = train_model(cfg, epochs=EPOCHS, device=None, out_dir=OUT)
        all_results[cfg['name']] = {'loss':loss_c,'acc':acc_c}
    
    # Plot comparisons
    os.makedirs(OUT, exist_ok=True)
    epochs = np.arange(1, EPOCHS+1)
    
    # Loss comparison
    plt.figure(figsize=(10,5))
    for name, res in all_results.items():
        plt.plot(epochs, res['loss'], marker='.', label=name, alpha=0.7)
    plt.xlabel('Epoch')
    plt.ylabel('Training Loss')
    plt.title('Task 1: Training Loss Comparison')
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.tight_layout()
    plt.savefig(os.path.join(OUT,'task1_loss_comparison.png'))
    plt.close()
    
    # Accuracy comparison
    plt.figure(figsize=(10,5))
    for name, res in all_results.items():
        plt.plot(epochs, res['acc'], marker='s', label=name, alpha=0.7)
    plt.xlabel('Epoch')
    plt.ylabel('Validation Accuracy (%)')
    plt.title('Task 1: Validation Accuracy Comparison')
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.tight_layout()
    plt.savefig(os.path.join(OUT,'task1_acc_comparison.png'))
    plt.close()
    
    # Print summary
    print('\nTask 1 Results Summary:')
    print('-' * 60)
    print(f'{"Experiment":<20} {"Best Acc":<10} {"Best Epoch":<10}')
    print('-' * 60)
    for name, res in all_results.items():
        best_acc = max(res['acc'])
        best_epoch = np.argmax(res['acc']) + 1
        print(f'{name:<20} {best_acc:<10.2f} {best_epoch:<10}')
    
    # Visualize filters from model
    model = VGG_A_BatchNorm()
    visualize_filters(model, os.path.join(OUT, 'task1_filter_visualization.png'))
    
    print(f'\nTask 1 completed. Results saved to {OUT}')


def task2_run():
    """Task 2: Batch Normalization - Compare VGG-A with and without BN."""
    print('\n' + '='*50)
    print('Running Task 2: Batch Normalization')
    print('='*50)
    
    OUT = 'outputs_task2'
    EPOCHS = 25
    set_random_seeds(2020, device='cuda' if torch.cuda.is_available() else 'cpu')
    
    # Test different learning rates for loss landscape
    learning_rates = [1e-3, 5e-4, 1e-4]
    
    # Train VGG-A without BN
    print('\nTraining VGG-A without BatchNorm...')
    vgg_a_losses = []
    vgg_a_accs = []
    
    for lr in learning_rates:
        print(f'  LR={lr}...')
        cfg = {'name':f'vgg_a_lr{lr}','model':'vgg_a','optimizer':'adam','lr':lr,'weight_decay':0}
        loss_c, acc_c = train_model(cfg, epochs=EPOCHS, device=None, out_dir=os.path.join(OUT, 'vgg_a'))
        vgg_a_losses.append(loss_c)
        vgg_a_accs.append(acc_c)
    
    # Train VGG-A with BN
    print('\nTraining VGG-A with BatchNorm...')
    vgg_bn_losses = []
    vgg_bn_accs = []
    
    for lr in learning_rates:
        print(f'  LR={lr}...')
        cfg = {'name':f'vgg_bn_lr{lr}','model':'vgg_bn','optimizer':'adam','lr':lr,'weight_decay':0}
        loss_c, acc_c = train_model(cfg, epochs=EPOCHS, device=None, out_dir=os.path.join(OUT, 'vgg_bn'))
        vgg_bn_losses.append(loss_c)
        vgg_bn_accs.append(acc_c)
    
    # Compute loss landscape (min/max curves)
    def compute_loss_landscape(loss_list):
        loss_array = np.array(loss_list)
        min_curve = np.min(loss_array, axis=0)
        max_curve = np.max(loss_array, axis=0)
        return min_curve, max_curve
    
    vgg_a_min, vgg_a_max = compute_loss_landscape(vgg_a_losses)
    vgg_bn_min, vgg_bn_max = compute_loss_landscape(vgg_bn_losses)
    
    # Plot loss landscape comparison
    os.makedirs(OUT, exist_ok=True)
    epochs = np.arange(1, EPOCHS+1)
    
    plt.figure(figsize=(10, 6))
    
    # VGG-A without BN
    plt.plot(epochs, vgg_a_max, '--', color='C0', label='VGG-A max')
    plt.plot(epochs, vgg_a_min, '-', color='C0', label='VGG-A min')
    plt.fill_between(epochs, vgg_a_min, vgg_a_max, color='C0', alpha=0.2)
    
    # VGG-A with BN
    plt.plot(epochs, vgg_bn_max, '--', color='C1', label='VGG-A+BN max')
    plt.plot(epochs, vgg_bn_min, '-', color='C1', label='VGG-A+BN min')
    plt.fill_between(epochs, vgg_bn_min, vgg_bn_max, color='C1', alpha=0.2)
    
    plt.xlabel('Epoch')
    plt.ylabel('Training Loss')
    plt.title('Task 2: Loss Landscape Comparison (VGG-A vs VGG-A+BN)')
    plt.legend()
    plt.savefig(os.path.join(OUT, 'task2_loss_landscape.png'))
    plt.close()
    
    # Plot accuracy comparison for best learning rate
    plt.figure(figsize=(10, 5))
    
    # Find best accuracy for each model
    best_vgg_a_acc = np.max(np.array(vgg_a_accs), axis=1)
    best_vgg_bn_acc = np.max(np.array(vgg_bn_accs), axis=1)
    
    labels = []
    values = []
    for i, lr in enumerate(learning_rates):
        labels.append(f'VGG-A (LR={lr})')
        values.append(best_vgg_a_acc[i])
        labels.append(f'VGG-A+BN (LR={lr})')
        values.append(best_vgg_bn_acc[i])
    
    plt.bar(labels, values, color=['C0', 'C1']*4)
    plt.xlabel('Model + Learning Rate')
    plt.ylabel('Best Validation Accuracy (%)')
    plt.title('Task 2: Accuracy Comparison (VGG-A vs VGG-A+BN)')
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, 'task2_acc_comparison.png'))
    plt.close()
    
    # Print summary
    print('\nTask 2 Results Summary:')
    print('-' * 60)
    print(f'{"Model":<20} {"LR":<10} {"Best Acc":<10}')
    print('-' * 60)
    for i, lr in enumerate(learning_rates):
        print(f'{"VGG-A":<20} {lr:<10} {max(vgg_a_accs[i]):<10.2f}')
        print(f'{"VGG-A+BN":<20} {lr:<10} {max(vgg_bn_accs[i]):<10.2f}')
    
    print(f'\nTask 2 completed. Results saved to {OUT}')


if __name__=='__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='HW3 Tasks: Task 1 and Task 2')
    parser.add_argument('--task', type=str, default='all',
                        help='Task to run: task1, task2, or all')
    
    args = parser.parse_args()
    
    if args.task == 'task1' or args.task == 'all':
        task1_run()
    
    if args.task == 'task2' or args.task == 'all':
        task2_run()
    
    print('\nAll tasks completed!')