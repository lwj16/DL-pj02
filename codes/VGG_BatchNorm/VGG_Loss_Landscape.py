import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from torch import nn
import numpy as np
import torch
import os
import random
from tqdm import tqdm as tqdm
try:
    from IPython import display
except Exception:
    class _DisplayShim:
        @staticmethod
        def clear_output(wait=True):
            return

    display = _DisplayShim()

from models.vgg import VGG_A
from models.vgg import VGG_A_BatchNorm # you need to implement this network
from data.loaders import get_cifar_loader

# ## Constants (parameters) initialization
device_id = [0,1,2,3]
num_workers = 4
batch_size = 128

# add our package dir to path
# set project root (hw3) relative to this file so reports go under hw3/reports
home_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
figures_path = os.path.join(home_path, 'reports', 'figures')
models_path = os.path.join(home_path, 'reports', 'models')

# Make sure you are using the right device.
device_id = device_id
os.environ["CUDA_DEVICE_ORDER"]="PCI_BUS_ID"
device = torch.device("cuda:{}".format(3) if torch.cuda.is_available() else "cpu")
print(device)
print(torch.cuda.get_device_name(3))



# Initialize your data loader and
# make sure that dataloader works
# as expected by observing one
# sample from it.
train_loader = get_cifar_loader(train=True)
val_loader = get_cifar_loader(train=False)
for X,y in train_loader:
    ## --------------------
    # Add code as needed
    #
    # show one sample shape to validate loader
    #
    ## --------------------
    print('sample X shape:', X.shape)
    print('sample y shape:', y.shape)
    break



# This function is used to calculate the accuracy of model classification
def get_accuracy(model, loader):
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

# Set a random seed to ensure reproducible results
def set_random_seeds(seed_value=0, device='cpu'):
    np.random.seed(seed_value)
    torch.manual_seed(seed_value)
    random.seed(seed_value)
    if device != 'cpu': 
        torch.cuda.manual_seed(seed_value)
        torch.cuda.manual_seed_all(seed_value)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


# We use this function to complete the entire
# training process. In order to plot the loss landscape,
# you need to record the loss value of each step.
# Of course, as before, you can test your model
# after drawing a training round and save the curve
# to observe the training
def plot_training_history(loss_curve, val_acc_curve, save_name='training_history.png'):
    epochs = np.arange(1, len(loss_curve) + 1)
    fig, ax_loss = plt.subplots(figsize=(12, 5))
    ax_acc = ax_loss.twinx()

    ax_loss.plot(epochs, loss_curve, color='tab:blue', marker='o', label='train loss')
    ax_acc.plot(epochs, val_acc_curve, color='tab:orange', marker='s', label='val accuracy')

    ax_loss.set_xlabel('Epoch')
    ax_loss.set_ylabel('Training Loss', color='tab:blue')
    ax_acc.set_ylabel('Validation Accuracy (%)', color='tab:orange')
    ax_loss.tick_params(axis='y', labelcolor='tab:blue')
    ax_acc.tick_params(axis='y', labelcolor='tab:orange')
    ax_loss.set_title('Training Loss and Validation Accuracy over Epochs')

    lines_loss, labels_loss = ax_loss.get_legend_handles_labels()
    lines_acc, labels_acc = ax_acc.get_legend_handles_labels()
    ax_loss.legend(lines_loss + lines_acc, labels_loss + labels_acc, loc='upper right')

    try:
        os.makedirs(figures_path, exist_ok=True)
        fpath = os.path.join(figures_path, save_name)
        fig.savefig(fpath)
        print('Saved full training history to', fpath)
    except Exception:
        fig.savefig(save_name)
        print('Saved full training history to', save_name)
    plt.close(fig)


def train(model, optimizer, criterion, train_loader, val_loader, scheduler=None, epochs_n=100, best_model_path=None):
    model.to(device)
    learning_curve = [np.nan] * epochs_n
    val_accuracy_curve = [np.nan] * epochs_n
    max_val_accuracy = 0
    max_val_accuracy_epoch = 0

    batches_n = len(train_loader)
    losses_list = []
    grads = []
    for epoch in tqdm(range(epochs_n), unit='epoch'):
        if scheduler is not None:
            scheduler.step()
        model.train()

        loss_list = []  # use this to record the loss value of each step
        grad = []  # use this to record the loss gradient of each step
        learning_curve[epoch] = 0  # maintain this to plot the training curve

        for data in train_loader:
            x, y = data
            x = x.to(device)
            y = y.to(device)
            optimizer.zero_grad()
            prediction = model(x)
            loss = criterion(prediction, y)
            loss_list.append(loss.item())
            learning_curve[epoch] += loss.item()

            optimizer.zero_grad()
            loss.backward()

            # record gradient norm
            total_norm = 0.0
            for p in model.parameters():
                if p.grad is not None:
                    param_norm = p.grad.data.norm(2).item()
                    total_norm += param_norm ** 2
            total_norm = total_norm ** 0.5
            grad.append(total_norm)

            optimizer.step()

        losses_list.append(loss_list)
        # store average grad norm for the epoch
        grads.append(np.mean(grad) if len(grad) > 0 else 0.0)
        learning_curve[epoch] = np.mean(loss_list) if len(loss_list) > 0 else np.nan

        # validation accuracy
        val_acc = get_accuracy(model, val_loader)
        val_accuracy_curve[epoch] = val_acc

    return learning_curve, val_accuracy_curve, grads


# Train your model
# feel free to modify
epo = 50
loss_save_path = ''
grad_save_path = ''

set_random_seeds(seed_value=2020, device=device)
model = VGG_A_BatchNorm()
lr = 0.001
optimizer = torch.optim.Adam(model.parameters(), lr = lr)
criterion = nn.CrossEntropyLoss()
loss, val_acc, grads = train(model, optimizer, criterion, train_loader, val_loader, epochs_n=epo)
np.savetxt(os.path.join(loss_save_path, 'loss.txt'), loss, fmt='%s', delimiter=' ')
np.savetxt(os.path.join(loss_save_path, 'val_acc.txt'), val_acc, fmt='%s', delimiter=' ')
np.savetxt(os.path.join(grad_save_path, 'grads.txt'), grads, fmt='%s', delimiter=' ')

# Maintain two lists: max_curve and min_curve,
# select the maximum value of loss in all models
# on the same step, add it to max_curve, and
# the minimum value to min_curve
min_curve = []
max_curve = []

# If we only trained one model, use its loss curve for both min/max.
if isinstance(loss, (list, np.ndarray)):
    arr = np.array(loss)
    min_curve = arr.copy()
    max_curve = arr.copy()
else:
    # fallback empty arrays
    min_curve = np.array([])
    max_curve = np.array([])

plot_training_history(loss, val_acc, save_name='training_history.png')


# Use this function to plot the final loss landscape,
# fill the area between the two curves can use plt.fill_between()
def plot_loss_landscape(min_curve, max_curve, save_name='loss_landscape.png'):
    """Plot min/max loss curves and fill between them.

    Args:
        min_curve: 1D array-like of minimum losses per epoch/step
        max_curve: 1D array-like of maximum losses per epoch/step
        save_name: filename to save under `figures_path` (or cwd fallback)
    """
    if len(min_curve) == 0 or len(max_curve) == 0:
        print('No curves to plot')
        return

    x = np.arange(len(min_curve))
    plt.figure(figsize=(8, 4))
    plt.plot(x, max_curve, label='max loss', color='C1')
    plt.plot(x, min_curve, label='min loss', color='C0')
    plt.fill_between(x, min_curve, max_curve, color='C0', alpha=0.2)
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Loss Landscape (min/max)')
    plt.legend()
    try:
        os.makedirs(figures_path, exist_ok=True)
        fpath = os.path.join(figures_path, save_name)
        plt.savefig(fpath)
        print('Saved loss landscape to', fpath)
    except Exception:
        plt.savefig(save_name)
        print('Saved loss landscape to', save_name)
    plt.close()


# draw final plot
plot_loss_landscape(min_curve, max_curve)