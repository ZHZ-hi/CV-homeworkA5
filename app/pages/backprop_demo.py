from __future__ import annotations

from typing import Tuple

import gradio as gr
import matplotlib.pyplot as plt
import numpy as np

from app.utils.plot_fonts import configure_matplotlib_chinese


PLOT_FONT = configure_matplotlib_chinese()


def _activation(x: np.ndarray, name: str) -> Tuple[np.ndarray, np.ndarray]:
    if name == "Sigmoid":
        y = 1.0 / (1.0 + np.exp(-x))
        return y, y * (1.0 - y)
    if name == "Tanh":
        y = np.tanh(x)
        return y, 1.0 - y**2
    if name == "Leaky ReLU":
        y = np.where(x > 0, x, 0.01 * x)
        dy = np.where(x > 0, 1.0, 0.01)
        return y, dy
    y = np.maximum(x, 0)
    dy = (x > 0).astype(np.float32)
    return y, dy


def run_backprop_demo(
    x1: float,
    x2: float,
    target: float,
    w1: float,
    w2: float,
    w3: float,
    w4: float,
    learning_rate: float,
    activation_name: str,
) -> Tuple[str, str, str, str, object]:
    x = np.array([[x1], [x2]], dtype=np.float32)
    w_hidden = np.array([[w1, w2], [w3, w4]], dtype=np.float32)
    w_out = np.array([[0.8, -0.3]], dtype=np.float32)
    b_hidden = np.array([[0.1], [-0.1]], dtype=np.float32)
    b_out = np.array([[0.05]], dtype=np.float32)

    z_hidden = w_hidden @ x + b_hidden
    a_hidden, grad_hidden = _activation(z_hidden, activation_name)
    z_out = w_out @ a_hidden + b_out
    y_pred = z_out[0, 0]
    loss = 0.5 * (y_pred - target) ** 2

    dloss_dy = y_pred - target
    grad_w_out = dloss_dy * a_hidden.T
    grad_b_out = np.array([[dloss_dy]], dtype=np.float32)
    hidden_error = (w_out.T * dloss_dy) * grad_hidden
    grad_w_hidden = hidden_error @ x.T
    grad_b_hidden = hidden_error

    new_w_hidden = w_hidden - learning_rate * grad_w_hidden
    new_w_out = w_out - learning_rate * grad_w_out

    history = [float(loss), float(0.5 * ((new_w_out @ a_hidden + b_out)[0, 0] - target) ** 2)]
    fig, ax = plt.subplots(figsize=(4.5, 3))
    ax.plot(["Before Update", "After Output Update"], history, marker="o", linewidth=2)
    ax.set_title("Loss Change")
    ax.set_ylabel("Loss")
    ax.grid(alpha=0.25)
    fig.tight_layout()

    overview = f"""
### 实验概览

- 网络结构：`2 输入 -> 2 隐藏节点 -> 1 输出`
- 激活函数：`{activation_name}`
- 学习率：`{learning_rate:.4f}`
- 输入：`[{x1:.3f}, {x2:.3f}]`
- 目标值：`{target:.4f}`
- 当前预测值：`{y_pred:.4f}`
- 当前损失：`{loss:.6f}`
"""

    forward_report = f"""
### 第 1 步：前向传播

- 隐藏层线性输出 `z1 = W1x + b1`：`{z_hidden.ravel().round(4).tolist()}`
- 隐藏层激活输出 `a1 = f(z1)`：`{a_hidden.ravel().round(4).tolist()}`
- 输出层线性结果 `z2 = W2a1 + b2`：`{y_pred:.4f}`
- 损失函数：`0.5 * (预测值 - 目标值)^2`
- 当前损失：`{loss:.6f}`
"""

    backward_report = f"""
### 第 2 步：反向传播

- 输出层误差项 `dL/dy`：`{float(dloss_dy):.4f}`
- 输出层权重梯度：`{grad_w_out.ravel().round(4).tolist()}`
- 输出层偏置梯度：`{grad_b_out.ravel().round(4).tolist()}`
- 隐藏层误差：`{hidden_error.ravel().round(4).tolist()}`
- 隐藏层权重梯度：`{grad_w_hidden.ravel().round(4).tolist()}`
- 隐藏层偏置梯度：`{grad_b_hidden.ravel().round(4).tolist()}`
"""

    update_report = f"""
### 第 3 步：参数更新

- 更新规则：`新参数 = 旧参数 - 学习率 * 梯度`
- 输出层更新后权重：`{new_w_out.ravel().round(4).tolist()}`
- 隐藏层更新后权重：`{new_w_hidden.ravel().round(4).tolist()}`
- 图中的第二个点表示“仅执行一次输出层更新后”的损失变化示意

说明：如果你想更明显地看到变化，可以尝试调大学习率，或者切换不同激活函数比较梯度大小。
"""
    return overview, forward_report, backward_report, update_report, fig


def build_backprop_tab() -> None:
    gr.Markdown(
        """
## 神经网络反向传播演示

这个页面不是在训练大模型，而是在把一次“前向传播 -> 计算损失 -> 反向传播 -> 参数更新”的过程拆开给你看。

### 你在这里实际做的事情

1. 输入两个数值，作为网络输入  
2. 选择激活函数和学习率  
3. 手动设定隐藏层初始权重  
4. 点击按钮后，观察一次完整的反向传播计算过程  

### 建议关注

- 切换不同激活函数后，隐藏层输出和梯度会如何变化
- 提高或降低学习率后，参数更新幅度是否合理
- 当目标值变化时，损失与梯度会如何联动

### 结果阅读

- `前向传播` 区块给出每一步的数值结果
- `反向传播` 区块给出各层权重梯度
- `损失变化示意` 用于直观观察一次更新后的变化趋势
"""
    )

    with gr.Row():
        with gr.Column(scale=1):
            gr.Markdown(
                """
### 参数设置

左侧用于设置输入、目标值、激活函数、学习率和初始权重。
修改这些值后再次运行，可以观察梯度和损失如何变化。
"""
            )
            x1 = gr.Number(value=0.5, label="输入 x1")
            x2 = gr.Number(value=0.8, label="输入 x2")
            target = gr.Number(value=1.0, label="目标值")
            activation_name = gr.Dropdown(
                ["Sigmoid", "Tanh", "ReLU", "Leaky ReLU"],
                value="Sigmoid",
                label="激活函数",
            )
            learning_rate = gr.Slider(0.01, 1.0, value=0.1, step=0.01, label="学习率")
            w1 = gr.Number(value=0.2, label="w1")
            w2 = gr.Number(value=-0.4, label="w2")
            w3 = gr.Number(value=0.7, label="w3")
            w4 = gr.Number(value=0.3, label="w4")
            run_btn = gr.Button("执行一次前向与反向传播", variant="primary")
        with gr.Column(scale=1):
            gr.Markdown(
                f"""
### 结果区

右侧会分 3 个步骤展示计算结果。当前绘图中文字体：`{PLOT_FONT or "未找到中文字体，已回退默认字体"}`
"""
            )
            overview = gr.Markdown()
            with gr.Row():
                forward_report = gr.Markdown()
                backward_report = gr.Markdown()
            update_report = gr.Markdown()
            loss_plot = gr.Plot(label="损失变化")

    run_btn.click(
        run_backprop_demo,
        inputs=[x1, x2, target, w1, w2, w3, w4, learning_rate, activation_name],
        outputs=[overview, forward_report, backward_report, update_report, loss_plot],
    )
