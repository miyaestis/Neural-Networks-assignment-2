import os
import json
import time
import random
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torchvision import datasets, transforms
from torch.utils.data import DataLoader


os.makedirs('results', exist_ok=True)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
seed = 42
torch.manual_seed(seed)
np.random.seed(seed)
random.seed(seed)
if torch.cuda.is_available():
    torch.cuda.manual_seed(seed)

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
])

train_dataset = datasets.CIFAR10(root='./data', train=True, download=True, transform=transform)
test_dataset = datasets.CIFAR10(root='./data', train=False, download=True, transform=transform)

batch_size = 128
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)


class ImprovedCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 32, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.conv3 = nn.Conv2d(64, 128, 3, padding=1)
        self.conv4 = nn.Conv2d(128, 256, 3, padding=1)
        self.fc1 = nn.Linear(256 * 2 * 2, 256)
        self.fc2 = nn.Linear(256, 10)

    def forward(self, x):
        x = torch.sigmoid(self.bn1(self.conv1(x)))
        x = F.max_pool2d(x, 2)
        x = torch.sigmoid(self.conv2(x))
        x = F.max_pool2d(x, 2)
        x = torch.sigmoid(self.conv3(x))
        x = F.max_pool2d(x, 2)
        x = torch.sigmoid(self.conv4(x))
        x = F.max_pool2d(x, 2)
        x = x.view(x.size(0), -1)
        x = torch.sigmoid(self.fc1(x))
        x = self.fc2(x)
        return x


class InitialMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(3 * 32 * 32, 512)
        self.fc2 = nn.Linear(512, 256)
        self.fc3 = nn.Linear(256, 10)

    def forward(self, x):
        x = x.view(x.size(0), -1)
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        x = self.fc3(x)
        return x


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def train_one_epoch(model, loader, optimizer, criterion):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()

    avg_loss = running_loss / len(loader)
    accuracy = 100.0 * correct / total
    return avg_loss, accuracy


def evaluate(model, loader, criterion):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            running_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

    avg_loss = running_loss / len(loader)
    accuracy = 100.0 * correct / total
    return avg_loss, accuracy


def run_experiment(model, model_name, num_epochs=15):
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    train_losses = []
    test_losses = []
    train_accs = []
    test_accs = []
    epoch_times = []

    for epoch in range(num_epochs):
        start_time = time.time()

        train_loss, train_acc = train_one_epoch(model, train_loader, optimizer, criterion)
        test_loss, test_acc = evaluate(model, test_loader, criterion)

        epoch_time = time.time() - start_time

        train_losses.append(train_loss)
        test_losses.append(test_loss)
        train_accs.append(train_acc)
        test_accs.append(test_acc)
        epoch_times.append(epoch_time)

        print(f'{model_name} Epoch {epoch+1}/{num_epochs}')
        print(f'Train Loss: {train_loss:.4f}')
        print(f'Train Accuracy: {train_acc:.2f}%')
        print(f'Test Loss: {test_loss:.4f}')
        print(f'Test Accuracy: {test_acc:.2f}%')
        print('-' * 40)

    return {
        'train_losses': train_losses,
        'test_losses': test_losses,
        'train_accs': train_accs,
        'test_accs': test_accs,
        'avg_epoch_time_sec': float(np.mean(epoch_times)),
        'final_train_loss': train_losses[-1],
        'final_train_acc': train_accs[-1],
        'final_test_loss': test_losses[-1],
        'final_test_acc': test_accs[-1],
    }


def plot_learning_curves(cnn_results, mlp_results):
    epochs = range(1, len(cnn_results['train_losses']) + 1)

    plt.figure(figsize=(12, 5))

    plt.subplot(1, 2, 1)
    plt.plot(epochs, cnn_results['train_losses'], label='CNN Train Loss')
    plt.plot(epochs, cnn_results['test_losses'], label='CNN Test Loss')
    plt.plot(epochs, mlp_results['train_losses'], label='MLP Train Loss')
    plt.plot(epochs, mlp_results['test_losses'], label='MLP Test Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('CNN vs MLP Loss')
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(epochs, cnn_results['train_accs'], label='CNN Train Accuracy')
    plt.plot(epochs, cnn_results['test_accs'], label='CNN Test Accuracy')
    plt.plot(epochs, mlp_results['train_accs'], label='MLP Train Accuracy')
    plt.plot(epochs, mlp_results['test_accs'], label='MLP Test Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy (%)')
    plt.title('CNN vs MLP Accuracy')
    plt.legend()

    plt.tight_layout()
    plt.savefig('results/task2_learning_curves.png', dpi=200)
    plt.close()


def visualize_cnn_filters(model):
    weights = model.conv1.weight.detach().cpu()[:16]

    fig, axes = plt.subplots(4, 4, figsize=(8, 8))
    for i, ax in enumerate(axes.flat):
        w = weights[i].permute(1, 2, 0)
        w = (w - w.min()) / (w.max() - w.min() + 1e-8)
        ax.imshow(w)
        ax.axis('off')

    plt.tight_layout()
    plt.savefig('results/task2_cnn_filters.png', dpi=200)
    plt.close()


def visualize_mlp_weights(model):
    weights = model.fc1.weight.detach().cpu()[:16]

    fig, axes = plt.subplots(4, 4, figsize=(8, 8))
    for i, ax in enumerate(axes.flat):
        w = weights[i].reshape(3, 32, 32).permute(1, 2, 0)
        w = (w - w.min()) / (w.max() - w.min() + 1e-8)
        ax.imshow(w)
        ax.axis('off')

    plt.tight_layout()
    plt.savefig('results/task2_mlp_weights.png', dpi=200)
    plt.close()


def save_metrics(cnn_results, mlp_results, cnn_model, mlp_model):
    metrics = {
        'CNN': {
            'training_loss': cnn_results['final_train_loss'],
            'training_accuracy': cnn_results['final_train_acc'],
            'test_accuracy': cnn_results['final_test_acc'],
            'num_parameters': count_parameters(cnn_model),
            'avg_epoch_time_sec': cnn_results['avg_epoch_time_sec']
        },
        'MLP': {
            'training_loss': mlp_results['final_train_loss'],
            'training_accuracy': mlp_results['final_train_acc'],
            'test_accuracy': mlp_results['final_test_acc'],
            'num_parameters': count_parameters(mlp_model),
            'avg_epoch_time_sec': mlp_results['avg_epoch_time_sec']
        }
    }

    with open('results/task2_metrics.json', 'w', encoding='utf-8') as f:
        json.dump(metrics, f, indent=2)

    print('Final comparison:')
    print(json.dumps(metrics, indent=2))


def main():
    cnn_model = ImprovedCNN().to(device)
    mlp_model = InitialMLP().to(device)

    cnn_results = run_experiment(cnn_model, 'CNN')
    mlp_results = run_experiment(mlp_model, 'MLP')

    plot_learning_curves(cnn_results, mlp_results)
    visualize_cnn_filters(cnn_model)
    visualize_mlp_weights(mlp_model)
    save_metrics(cnn_results, mlp_results, cnn_model, mlp_model)


if __name__ == '__main__':
    main()