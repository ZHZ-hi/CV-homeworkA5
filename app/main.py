from __future__ import annotations

import gradio as gr

from app.pages.backprop_demo import build_backprop_tab
from app.pages.cnn_lenet import build_cnn_tab
from app.pages.hog_bow_svm import build_hog_tab
from app.pages.home import build_home_tab
from app.pages.resnet_compare import build_resnet_tab


def build_app() -> gr.Blocks:
    with gr.Blocks(title="图像处理学习平台") as demo:
        gr.Markdown(
            """
# 图像处理学习平台

课程主题：传统图像处理与深度学习方法对比实验  
平台定位：面向课程学习与实验展示的交互式 Web 应用
"""
        )
        gr.Markdown(
            """
本项目将经典特征工程方法、神经网络训练机制和卷积网络实验放到同一套界面中展示，
方便从“原理理解”“参数调节”“结果观察”三个角度进行学习。
"""
        )

        with gr.Tabs():
            with gr.Tab("首页"):
                build_home_tab()
            with gr.Tab("传统方法：HOG + BoW + SVM"):
                build_hog_tab()
            with gr.Tab("反向传播演示"):
                build_backprop_tab()
            with gr.Tab("CNN 训练与测试"):
                build_cnn_tab()
            with gr.Tab("ResNet 对比"):
                build_resnet_tab()

        gr.Markdown(
            """
---
提示：建议按照“反向传播 -> HOG + BoW + SVM -> CNN -> ResNet 对比”的顺序体验，
这样更容易形成从基础原理到复杂模型的完整学习路径。
"""
        )

    return demo


if __name__ == "__main__":
    build_app().launch()
