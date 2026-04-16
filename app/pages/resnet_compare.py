from __future__ import annotations

import time
from typing import Tuple

import gradio as gr
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.datasets import load_digits
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from torchvision import models


TORCH_DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
RESNET_SPECS = {
    "ResNet18": (models.resnet18, models.ResNet18_Weights.DEFAULT),
    "ResNet34": (models.resnet34, models.ResNet34_Weights.DEFAULT),
    "ResNet50": (models.resnet50, models.ResNet50_Weights.DEFAULT),
}


def _prepare_digits_for_resnet(batch_size: int) -> tuple[DataLoader, DataLoader]:
    digits = load_digits()
    images = digits.images.astype(np.float32) / 16.0
    images = images[:, None, :, :]
    images = np.repeat(images, 3, axis=1)

    x_train, x_test, y_train, y_test = train_test_split(
        images,
        digits.target.astype(np.int64),
        test_size=0.2,
        random_state=42,
        stratify=digits.target,
    )

    x_train = torch.tensor(x_train, dtype=torch.float32)
    x_test = torch.tensor(x_test, dtype=torch.float32)
    y_train = torch.tensor(y_train, dtype=torch.long)
    y_test = torch.tensor(y_test, dtype=torch.long)

    train_dataset = TensorDataset(x_train, y_train)
    test_dataset = TensorDataset(x_test, y_test)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    return train_loader, test_loader


def _resize_for_resnet(images: torch.Tensor) -> torch.Tensor:
    return F.interpolate(images, size=(64, 64), mode="bilinear", align_corners=False)


def _build_resnet(model_name: str, use_pretrained: bool) -> tuple[nn.Module, str]:
    builder, weights = RESNET_SPECS[model_name]
    note = "未使用预训练权重。"
    try:
        model = builder(weights=weights if use_pretrained else None)
        if use_pretrained:
            note = "成功加载 ImageNet 预训练权重。"
    except Exception as exc:  # pragma: no cover
        model = builder(weights=None)
        note = f"预训练权重不可用，已自动回退为随机初始化。原因：{exc}"

    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, 10)
    return model, note


def _train_one_model(
    model_name: str,
    train_loader: DataLoader,
    test_loader: DataLoader,
    epochs: int,
    learning_rate: float,
    optimizer_name: str,
    use_pretrained: bool,
    fine_tune_mode: str,
) -> tuple[dict, list[float], list[float]]:
    torch.manual_seed(42)
    np.random.seed(42)

    model, preload_note = _build_resnet(model_name, use_pretrained)
    model = model.to(TORCH_DEVICE)

    if use_pretrained and fine_tune_mode == "冻结主干":
        for param in model.parameters():
            param.requires_grad = False
        for param in model.fc.parameters():
            param.requires_grad = True

    trainable_params = filter(lambda p: p.requires_grad, model.parameters())
    if optimizer_name == "Adam":
        optimizer = torch.optim.Adam(trainable_params, lr=learning_rate)
    elif optimizer_name == "SGD + Momentum":
        optimizer = torch.optim.SGD(trainable_params, lr=learning_rate, momentum=0.9)
    else:
        optimizer = torch.optim.SGD(trainable_params, lr=learning_rate)

    criterion = nn.CrossEntropyLoss()
    train_start = time.perf_counter()
    train_losses: list[float] = []
    test_accuracies: list[float] = []

    for _ in range(epochs):
        model.train()
        running_loss = 0.0
        total_train = 0
        for images, labels in train_loader:
            images = _resize_for_resnet(images).to(TORCH_DEVICE)
            labels = labels.to(TORCH_DEVICE)

            optimizer.zero_grad()
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

            batch_size_now = labels.size(0)
            running_loss += loss.item() * batch_size_now
            total_train += batch_size_now

        train_losses.append(running_loss / max(total_train, 1))

        model.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for images, labels in test_loader:
                images = _resize_for_resnet(images).to(TORCH_DEVICE)
                labels = labels.to(TORCH_DEVICE)
                logits = model(images)
                preds = logits.argmax(dim=1)
                correct += (preds == labels).sum().item()
                total += labels.size(0)
        test_accuracies.append(correct / max(total, 1))

    train_time = time.perf_counter() - train_start

    model.eval()
    correct = 0
    total = 0
    preds_all = []
    labels_all = []
    inference_times = []

    with torch.no_grad():
        for images, labels in test_loader:
            images = _resize_for_resnet(images).to(TORCH_DEVICE)
            labels = labels.to(TORCH_DEVICE)

            if TORCH_DEVICE.type == "cuda":
                torch.cuda.synchronize()
            infer_start = time.perf_counter()
            logits = model(images)
            if TORCH_DEVICE.type == "cuda":
                torch.cuda.synchronize()
            inference_times.append((time.perf_counter() - infer_start) * 1000 / labels.size(0))

            preds = logits.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
            preds_all.append(preds.cpu().numpy())
            labels_all.append(labels.cpu().numpy())

    predictions = np.concatenate(preds_all)
    y_true = np.concatenate(labels_all)
    acc = correct / total
    params_m = sum(p.numel() for p in model.parameters()) / 1_000_000
    cm = confusion_matrix(y_true, predictions, labels=list(range(10)))

    result = {
        "模型": model_name,
        "参数量(M)": round(params_m, 2),
        "准确率": round(acc, 4),
        "训练时间(s)": round(train_time, 2),
        "单样本推理(ms)": round(float(np.mean(inference_times)), 3),
        "备注": preload_note,
    }
    return result, train_losses, test_accuracies


def _build_interpretation(
    df: pd.DataFrame,
    use_pretrained: bool,
    fine_tune_mode: str,
    epochs: int,
) -> str:
    best_row = df.sort_values("准确率", ascending=False).iloc[0]
    worst_row = df.sort_values("准确率", ascending=True).iloc[0]

    lines = [
        f"- 当前实验中准确率最高的是 `{best_row['模型']}`，最低的是 `{worst_row['模型']}`。",
    ]

    if best_row["模型"] != "ResNet50":
        lines.append("- 更深的网络这次没有占优，说明在当前任务下“模型更深”并不等于“效果一定更好”。")

    if epochs <= 2:
        lines.append("- 当前训练轮数较少，浅层模型通常更容易在短时间内收敛，而深层模型往往需要更多训练轮数。")

    if use_pretrained and fine_tune_mode == "冻结主干":
        lines.append("- 你当前使用的是“冻结主干”策略，只训练最后一层；如果数据分布与 ImageNet 差异较大，这种方式可能限制深层模型发挥。")

    if use_pretrained and fine_tune_mode == "微调全部层":
        lines.append("- 虽然已经微调全部层，但 digits 数据集规模很小，深层模型依然可能因为任务过于简单而没有优势。")

    if not use_pretrained:
        lines.append("- 当前没有使用预训练权重，深层模型需要从头学习更多参数，在小数据集和少量 epoch 下更不容易稳定收敛。")

    lines.append("- 当前数据集是 `8x8` 的手写数字，再放大到 `64x64` 输入 ResNet，信息量并没有明显增加，这也会削弱深层网络的优势。")
    return "\n".join(lines)


def compare_resnets(
    use_pretrained: bool,
    optimizer_name: str,
    epochs: int,
    learning_rate: float,
    batch_size: int,
    fine_tune_mode: str,
) -> Tuple[pd.DataFrame, object, str]:
    train_loader, test_loader = _prepare_digits_for_resnet(batch_size)

    rows = []
    notes = []
    histories: dict[str, tuple[list[float], list[float]]] = {}

    for model_name in RESNET_SPECS:
        result, train_losses, test_accuracies = _train_one_model(
            model_name=model_name,
            train_loader=train_loader,
            test_loader=test_loader,
            epochs=epochs,
            learning_rate=learning_rate,
            optimizer_name=optimizer_name,
            use_pretrained=use_pretrained,
            fine_tune_mode=fine_tune_mode,
        )
        rows.append(result)
        notes.append(f"- {model_name}: {result['备注']}")
        histories[model_name] = (train_losses, test_accuracies)

    df = pd.DataFrame(rows)

    fig, axes = plt.subplots(1, 3, figsize=(16, 4))
    axes[0].bar(df["模型"], df["准确率"], color=["#4C72B0", "#55A868", "#C44E52"])
    axes[0].set_title("Accuracy Comparison")
    axes[0].set_ylim(0, 1.0)
    axes[0].set_ylabel("Accuracy")

    axes[1].bar(df["模型"], df["单样本推理(ms)"], color=["#8172B3", "#CCB974", "#64B5CD"])
    axes[1].set_title("Inference Time Comparison")
    axes[1].set_ylabel("ms / sample")

    xs = np.arange(1, epochs + 1)
    for model_name, (train_losses, test_accuracies) in histories.items():
        axes[2].plot(xs, test_accuracies, marker="o", label=f"{model_name} Acc")
        axes[2].plot(xs, train_losses, linestyle="--", alpha=0.7, label=f"{model_name} Loss")
    axes[2].set_title("Training Curves")
    axes[2].set_xlabel("Epoch")
    axes[2].set_ylabel("Value")
    axes[2].legend(fontsize=8)
    fig.tight_layout()

    best_model = df.sort_values("准确率", ascending=False).iloc[0]["模型"]
    interpretation = _build_interpretation(df, use_pretrained, fine_tune_mode, epochs)
    summary = f"""
### 真实 ResNet 对比结果

- 数据集：`sklearn digits`，输入已缩放到 `64 x 64`
- 设备：`{TORCH_DEVICE.type}`
- 是否使用预训练：{"是" if use_pretrained else "否"}
- 微调方式：{fine_tune_mode}
- 优化器：{optimizer_name}
- Epoch：{epochs}
- 学习率：{learning_rate}
- Batch size：{batch_size}
- 当前准确率最高模型：`{best_model}`

### 权重加载说明

{chr(10).join(notes)}

### 结果解释

{interpretation}

说明：为了保证页面可运行且适合学习，这里采用小数据集做真实对比。后续可以进一步替换成 CIFAR-10 或猫狗数据集。
"""
    return df, fig, summary


def build_resnet_tab() -> None:
    gr.Markdown(
        """
## 不同深度 ResNet 性能对比

这一页现在会真实运行 `ResNet18 / ResNet34 / ResNet50` 的小规模评测，
对比参数量、准确率、训练时间和推理速度。为了保证本地学习体验，当前先使用离线 digits 数据集。

### 建议关注

- 网络越深时，准确率是否一定更高
- 预训练权重在小数据集上是否一定带来提升
- “冻结主干”和“微调全部层”对结果的影响是否一致
- 参数量增加后，推理时间与训练时间的变化是否值得

### 结果阅读

- `对比结果表` 适合横向比较不同模型的核心指标
- `准确率对比` 可观察模型效果差异
- `推理耗时对比` 可观察模型复杂度带来的代价
- `训练曲线` 可观察不同模型在当前 epoch 下的收敛情况
"""
    )

    with gr.Row():
        with gr.Column(scale=1):
            use_pretrained = gr.Checkbox(value=True, label="使用预训练权重")
            fine_tune_mode = gr.Radio(["冻结主干", "微调全部层"], value="冻结主干", label="微调方式")
            optimizer_name = gr.Dropdown(["SGD", "SGD + Momentum", "Adam"], value="Adam", label="优化器")
            epochs = gr.Slider(1, 10, value=3, step=1, label="Epoch")
            learning_rate = gr.Slider(0.0001, 0.01, value=0.001, step=0.0001, label="学习率")
            batch_size = gr.Dropdown([16, 32, 64], value=32, label="Batch size")
            run_btn = gr.Button("开始真实对比", variant="primary")
        with gr.Column(scale=1):
            result_table = gr.Dataframe(label="ResNet 对比结果", interactive=False)
            comparison_plot = gr.Plot(label="准确率、推理耗时与训练曲线")
            summary = gr.Markdown()

    run_btn.click(
        compare_resnets,
        inputs=[use_pretrained, optimizer_name, epochs, learning_rate, batch_size, fine_tune_mode],
        outputs=[result_table, comparison_plot, summary],
    )
