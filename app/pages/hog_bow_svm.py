from __future__ import annotations

from typing import Tuple

import gradio as gr
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

try:
    from skimage.color import rgb2gray
    from skimage.feature import hog
    from sklearn.cluster import KMeans
    from sklearn.datasets import load_digits
    from sklearn.metrics import accuracy_score, confusion_matrix
    from sklearn.model_selection import train_test_split
    from sklearn.svm import SVC
except Exception:  # pragma: no cover - optional dependency guard
    hog = None
    rgb2gray = None
    KMeans = None
    SVC = None
    accuracy_score = None
    confusion_matrix = None
    load_digits = None
    train_test_split = None


def _to_gray_array(image: Image.Image) -> np.ndarray:
    image = image.convert("RGB").resize((128, 128))
    arr = np.asarray(image).astype(np.float32) / 255.0
    if rgb2gray is not None:
        return rgb2gray(arr)
    return arr.mean(axis=2)


def _extract_patch_descriptors(
    image: np.ndarray,
    orientations: int,
    patch_size: int = 4,
    stride: int = 2,
) -> np.ndarray:
    descriptors = []
    height, width = image.shape
    for y in range(0, height - patch_size + 1, stride):
        for x in range(0, width - patch_size + 1, stride):
            patch = image[y : y + patch_size, x : x + patch_size]
            descriptor = hog(
                patch,
                orientations=orientations,
                pixels_per_cell=(2, 2),
                cells_per_block=(1, 1),
                visualize=False,
                feature_vector=True,
            )
            descriptors.append(descriptor)
    return np.asarray(descriptors, dtype=np.float32)


def _build_bow_histogram(descriptors: np.ndarray, kmeans: KMeans) -> np.ndarray:
    words = kmeans.predict(descriptors)
    hist, _ = np.histogram(words, bins=np.arange(kmeans.n_clusters + 1))
    hist = hist.astype(np.float32)
    if hist.sum() > 0:
        hist /= hist.sum()
    return hist


def train_hog_bow_svm(
    vocab_size: int,
    svm_c: float,
    orientations: int,
) -> Tuple[str, object, object, pd.DataFrame]:
    if hog is None or KMeans is None or SVC is None or load_digits is None:
        return "依赖未安装，需先安装 scikit-image 和 scikit-learn。", None, None, pd.DataFrame()

    digits = load_digits()
    images = digits.images.astype(np.float32) / 16.0
    labels = digits.target.astype(np.int64)

    x_train, x_test, y_train, y_test = train_test_split(
        images,
        labels,
        test_size=0.2,
        random_state=42,
        stratify=labels,
    )

    train_descriptors = []
    for image in x_train:
        train_descriptors.append(_extract_patch_descriptors(image, orientations))
    all_descriptors = np.vstack(train_descriptors)

    n_clusters = min(vocab_size, len(all_descriptors))
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    kmeans.fit(all_descriptors)

    train_histograms = np.vstack([_build_bow_histogram(desc, kmeans) for desc in train_descriptors])
    test_descriptors = [_extract_patch_descriptors(image, orientations) for image in x_test]
    test_histograms = np.vstack([_build_bow_histogram(desc, kmeans) for desc in test_descriptors])

    clf = SVC(C=svm_c, kernel="linear")
    clf.fit(train_histograms, y_train)
    predictions = clf.predict(test_histograms)
    acc = accuracy_score(y_test, predictions)
    cm = confusion_matrix(y_test, predictions, labels=list(range(10)))

    sample_image = x_test[0]
    _, hog_image = hog(
        sample_image,
        orientations=orientations,
        pixels_per_cell=(2, 2),
        cells_per_block=(1, 1),
        visualize=True,
        feature_vector=True,
    )
    sample_hist = test_histograms[0]

    fig_hog, ax_hog = plt.subplots(figsize=(4, 4))
    ax_hog.imshow(hog_image, cmap="gray")
    ax_hog.set_title("HOG Visualization")
    ax_hog.axis("off")

    fig_result, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].bar(np.arange(len(sample_hist)), sample_hist)
    axes[0].set_title("BoW Histogram")
    axes[0].set_xlabel("Visual Word")
    axes[0].set_ylabel("Frequency")

    im = axes[1].imshow(cm, cmap="Blues")
    axes[1].set_title("Confusion Matrix")
    axes[1].set_xlabel("Predicted Label")
    axes[1].set_ylabel("True Label")
    fig_result.colorbar(im, ax=axes[1], fraction=0.046, pad=0.04)
    fig_result.tight_layout()

    sample_rows = []
    for idx in range(min(12, len(predictions))):
        sample_rows.append(
            {
                "样本序号": idx,
                "真实标签": int(y_test[idx]),
                "预测标签": int(predictions[idx]),
                "是否正确": "是" if int(y_test[idx]) == int(predictions[idx]) else "否",
            }
        )

    summary = f"""
### 真实训练结果

- 数据集：`sklearn digits`（离线可用）
- 图像大小：`8 x 8`
- HOG orientations：{orientations}
- 视觉词袋大小：{n_clusters}
- SVM C：{svm_c}
- 训练样本数：{len(x_train)}
- 测试样本数：{len(x_test)}
- 测试准确率：{acc:.4f}
- 示例测试样本真实标签：{int(y_test[0])}
- 示例测试样本预测标签：{int(predictions[0])}

说明：当前版本使用真实小数据集完成 HOG + BoW + SVM 全流程，适合学习传统视觉方法的整体思路。
"""
    return summary, fig_hog, fig_result, pd.DataFrame(sample_rows)


def analyze_uploaded_image(
    image: Image.Image | None,
    orientations: int,
) -> Tuple[str, object]:
    if image is None:
        return "请先上传一张图片。", None
    if hog is None:
        return "依赖未安装，需先安装 scikit-image。", None

    gray = _to_gray_array(image)
    features, hog_image = hog(
        gray,
        orientations=orientations,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2),
        visualize=True,
        feature_vector=True,
    )

    fig_hog, ax_hog = plt.subplots(figsize=(4, 4))
    ax_hog.imshow(hog_image, cmap="gray")
    ax_hog.set_title("Uploaded Image HOG")
    ax_hog.axis("off")

    summary = f"""
### 上传图片 HOG 分析

- HOG 特征维度：{len(features)}
- 图像尺寸：{gray.shape[0]} x {gray.shape[1]}

说明：上传图片部分当前先用于帮助观察 HOG 特征形态；分类模型训练仍基于离线 digits 数据集。
"""
    return summary, fig_hog


def build_hog_tab() -> None:
    gr.Markdown(
        """
## HOG + Bag of Words + SVM

本实验展示传统图像分类方法的完整流程：先提取局部 HOG 特征，再通过聚类构造视觉词袋，
最后使用 SVM 分类器完成识别。当前页面使用离线可用的小型手写数字数据集，便于快速观察参数变化。

### 建议关注

- `词袋大小` 变化后，分类效果是否明显变化
- `HOG orientations` 增大后，特征表达是否更细致
- SVM 的 `C` 参数变化后，分类边界会如何影响结果

### 结果阅读

- `HOG 可视化` 用于观察局部梯度方向分布
- `词袋直方图` 反映图像在视觉词空间中的表示
- `混淆矩阵` 用于查看哪些类别更容易混淆
"""
    )

    with gr.Row():
        with gr.Column(scale=1):
            vocab_size = gr.Slider(4, 32, value=12, step=1, label="词袋大小")
            svm_c = gr.Slider(0.1, 5.0, value=1.0, step=0.1, label="SVM C")
            orientations = gr.Slider(4, 12, value=9, step=1, label="HOG orientations")
            train_btn = gr.Button("开始真实训练", variant="primary")
            gr.Markdown("### 可选分析")
            gr.Markdown("上传任意图片，观察其 HOG 特征可视化结果。")
            image = gr.Image(type="pil", label="输入图片")
            analyze_btn = gr.Button("分析上传图片")
        with gr.Column(scale=1):
            summary = gr.Markdown()
            hog_plot = gr.Plot(label="HOG 可视化")
            result_plot = gr.Plot(label="词袋直方图与混淆矩阵")
            sample_table = gr.Dataframe(label="测试样本预测结果", interactive=False)
            upload_summary = gr.Markdown()
            upload_hog_plot = gr.Plot(label="上传图片 HOG 可视化")

    train_btn.click(
        train_hog_bow_svm,
        inputs=[vocab_size, svm_c, orientations],
        outputs=[summary, hog_plot, result_plot, sample_table],
    )
    analyze_btn.click(
        analyze_uploaded_image,
        inputs=[image, orientations],
        outputs=[upload_summary, upload_hog_plot],
    )
