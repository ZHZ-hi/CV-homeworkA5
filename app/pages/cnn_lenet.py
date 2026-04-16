from __future__ import annotations

from typing import Tuple

import gradio as gr
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.datasets import load_digits
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


TORCH_DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _activation_module(name: str) -> nn.Module:
    if name == "Sigmoid":
        return nn.Sigmoid()
    if name == "Tanh":
        return nn.Tanh()
    if name == "Leaky ReLU":
        return nn.LeakyReLU(0.01)
    return nn.ReLU()


class SmallLeNet(nn.Module):
    def __init__(self, activation_name: str) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 6, kernel_size=3, padding=1),
            _activation_module(activation_name),
            nn.AvgPool2d(2),
            nn.Conv2d(6, 16, kernel_size=3, padding=1),
            _activation_module(activation_name),
            nn.AvgPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(16 * 2 * 2, 64),
            _activation_module(activation_name),
            nn.Linear(64, 10),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        return self.classifier(x)


def _build_optimizer(name: str, model: nn.Module, learning_rate: float) -> torch.optim.Optimizer:
    if name == "Adam":
        return torch.optim.Adam(model.parameters(), lr=learning_rate)
    if name == "SGD + Momentum":
        return torch.optim.SGD(model.parameters(), lr=learning_rate, momentum=0.9)
    return torch.optim.SGD(model.parameters(), lr=learning_rate)


def _prepare_digits_data(batch_size: int) -> tuple[DataLoader, DataLoader, torch.Tensor, torch.Tensor]:
    digits = load_digits()
    images = digits.images.astype(np.float32) / 16.0
    images = images[:, None, :, :]
    labels = digits.target.astype(np.int64)

    x_train, x_test, y_train, y_test = train_test_split(
        images,
        labels,
        test_size=0.2,
        random_state=42,
        stratify=labels,
    )

    train_dataset = TensorDataset(
        torch.tensor(x_train, dtype=torch.float32),
        torch.tensor(y_train, dtype=torch.long),
    )
    test_dataset = TensorDataset(
        torch.tensor(x_test, dtype=torch.float32),
        torch.tensor(y_test, dtype=torch.long),
    )

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    return train_loader, test_loader, torch.tensor(x_test, dtype=torch.float32), torch.tensor(y_test, dtype=torch.long)


def train_lenet_digits(
    epochs: int,
    learning_rate: float,
    batch_size: int,
    optimizer_name: str,
    activation_name: str,
) -> Tuple[str, object, pd.DataFrame]:
    torch.manual_seed(42)
    np.random.seed(42)

    train_loader, test_loader, x_test, y_test = _prepare_digits_data(batch_size)
    model = SmallLeNet(activation_name).to(TORCH_DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = _build_optimizer(optimizer_name, model, learning_rate)

    train_losses: list[float] = []
    test_accuracies: list[float] = []

    for _epoch in range(epochs):
        model.train()
        running_loss = 0.0
        total = 0
        for images, labels in train_loader:
            images = images.to(TORCH_DEVICE)
            labels = labels.to(TORCH_DEVICE)

            optimizer.zero_grad()
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

            current_batch = labels.size(0)
            running_loss += loss.item() * current_batch
            total += current_batch

        train_losses.append(running_loss / total)

        model.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for images, labels in test_loader:
                images = images.to(TORCH_DEVICE)
                labels = labels.to(TORCH_DEVICE)
                preds = model(images).argmax(dim=1)
                correct += (preds == labels).sum().item()
                total += labels.size(0)
        test_accuracies.append(correct / total)

    model.eval()
    with torch.no_grad():
        logits = model(x_test.to(TORCH_DEVICE))
        predictions = logits.argmax(dim=1).cpu().numpy()

    y_true = y_test.numpy()
    cm = confusion_matrix(y_true, predictions, labels=list(range(10)))

    sample_rows = []
    for idx in range(min(12, len(predictions))):
        sample_rows.append(
            {
                "样本序号": idx,
                "真实标签": int(y_true[idx]),
                "预测标签": int(predictions[idx]),
                "是否正确": "是" if int(y_true[idx]) == int(predictions[idx]) else "否",
            }
        )

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    xs = np.arange(1, epochs + 1)
    axes[0].plot(xs, train_losses, marker="o")
    axes[0].set_title("Training Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")

    im = axes[1].imshow(cm, cmap="Blues")
    axes[1].set_title("Confusion Matrix")
    axes[1].set_xlabel("Predicted Label")
    axes[1].set_ylabel("True Label")
    fig.colorbar(im, ax=axes[1], fraction=0.046, pad=0.04)
    fig.tight_layout()

    summary = f"""
### 真实训练结果

- 数据集：`sklearn digits`（离线可用，适合当前学习版项目）
- 模型：LeNet 风格 CNN
- 设备：`{TORCH_DEVICE.type}`
- Epoch：{epochs}
- 学习率：{learning_rate}
- Batch size：{batch_size}
- 优化器：{optimizer_name}
- 激活函数：{activation_name}
- 最终测试准确率：{test_accuracies[-1]:.4f}
- 最终训练损失：{train_losses[-1]:.4f}

说明：当前先用离线手写数字数据集打通真实训练流程，后续可以再切换到 `MNIST`。
"""
    return summary, fig, pd.DataFrame(sample_rows)


def build_cnn_tab() -> None:
    gr.Markdown(
        """
## CNN 训练与测试

这一页已经接入真实训练流程。当前优先使用离线可用的手写数字数据集，
这样不需要额外下载数据，也更适合先理解卷积网络训练过程。

### 建议关注

- 不同优化器在相同 epoch 下的收敛速度差异
- 激活函数变化后，训练损失和测试精度是否有明显区别
- batch size 调整后，训练稳定性和速度是否变化

### 结果阅读

- `训练损失` 用于观察模型是否逐步收敛
- `混淆矩阵` 用于查看哪些数字容易被误判
- `测试样本预测结果` 可帮助定位具体分类错误
"""
    )

    with gr.Row():
        with gr.Column(scale=1):
            epochs = gr.Slider(1, 15, value=5, step=1, label="Epoch")
            learning_rate = gr.Slider(0.0005, 0.1, value=0.01, step=0.0005, label="学习率")
            batch_size = gr.Dropdown([16, 32, 64, 128], value=32, label="Batch size")
            optimizer_name = gr.Dropdown(["SGD", "SGD + Momentum", "Adam"], value="Adam", label="优化器")
            activation_name = gr.Dropdown(
                ["ReLU", "Sigmoid", "Tanh", "Leaky ReLU"],
                value="ReLU",
                label="激活函数",
            )
            run_btn = gr.Button("开始真实训练", variant="primary")
        with gr.Column(scale=1):
            report = gr.Markdown()
            training_plot = gr.Plot(label="训练损失与混淆矩阵")
            sample_table = gr.Dataframe(label="测试样本预测结果", interactive=False)

    run_btn.click(
        train_lenet_digits,
        inputs=[epochs, learning_rate, batch_size, optimizer_name, activation_name],
        outputs=[report, training_plot, sample_table],
    )
