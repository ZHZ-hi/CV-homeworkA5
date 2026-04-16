from __future__ import annotations

import io

import pandas as pd
import streamlit as st
from PIL import Image

from app.pages.backprop_demo import run_backprop_demo
from app.pages.cnn_lenet import train_lenet_digits
from app.pages.hog_bow_svm import analyze_uploaded_image, train_hog_bow_svm
from app.pages.resnet_compare import compare_resnets


st.set_page_config(
    page_title="图像处理学习平台",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)


def inject_custom_styles() -> None:
    st.markdown(
        """
<style>
    .stApp {
        background:
            radial-gradient(circle at top left, rgba(243, 219, 186, 0.55), transparent 28%),
            radial-gradient(circle at top right, rgba(182, 212, 240, 0.45), transparent 22%),
            linear-gradient(180deg, #f8f4ee 0%, #f6f8fb 42%, #fbfaf7 100%);
        color: #1f2933;
    }
    .block-container {
        padding-top: 2rem;
        padding-bottom: 3rem;
        max-width: 1280px;
    }
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #17324d 0%, #244d6f 100%);
        border-right: 1px solid rgba(255,255,255,0.08);
    }
    [data-testid="stSidebar"] * {
        color: #f7fbff;
    }
    .hero-card {
        padding: 1.6rem 1.8rem;
        border-radius: 24px;
        background: linear-gradient(135deg, rgba(255,255,255,0.92), rgba(249,242,232,0.88));
        border: 1px solid rgba(115, 138, 164, 0.18);
        box-shadow: 0 20px 45px rgba(34, 57, 81, 0.10);
        margin-bottom: 1rem;
    }
    .hero-title {
        font-size: 2.35rem;
        font-weight: 800;
        color: #17324d;
        margin-bottom: 0.35rem;
        letter-spacing: -0.02em;
    }
    .hero-kicker {
        display: inline-block;
        margin-bottom: 0.7rem;
        padding: 0.3rem 0.7rem;
        border-radius: 999px;
        background: rgba(24, 58, 87, 0.08);
        color: #29506f;
        font-size: 0.82rem;
        font-weight: 700;
        letter-spacing: 0.04em;
    }
    .hero-subtitle {
        font-size: 1rem;
        color: #4f6478;
        margin-bottom: 0;
    }
    .section-card {
        padding: 1.1rem 1.15rem;
        border-radius: 20px;
        background: rgba(255, 255, 255, 0.84);
        border: 1px solid rgba(118, 141, 168, 0.16);
        box-shadow: 0 8px 24px rgba(31, 41, 51, 0.05);
        margin-bottom: 1rem;
    }
    .section-title {
        font-size: 1.05rem;
        font-weight: 700;
        color: #17324d;
        margin-bottom: 0.35rem;
    }
    .muted-text {
        color: #5f7183;
        font-size: 0.96rem;
        line-height: 1.6;
    }
    .chip-row {
        display: flex;
        flex-wrap: wrap;
        gap: 0.55rem;
        margin-top: 0.8rem;
    }
    .chip {
        background: linear-gradient(135deg, #183a57, #295b81);
        color: #f7fbff;
        border-radius: 999px;
        padding: 0.36rem 0.8rem;
        font-size: 0.84rem;
        font-weight: 600;
    }
    .metric-card {
        padding: 0.95rem 1rem;
        border-radius: 18px;
        background: linear-gradient(180deg, rgba(255,255,255,0.92), rgba(247,249,252,0.84));
        border: 1px solid rgba(118, 141, 168, 0.14);
        box-shadow: 0 8px 24px rgba(31, 41, 51, 0.05);
        min-height: 110px;
    }
    .metric-label {
        color: #667788;
        font-size: 0.88rem;
        font-weight: 600;
        margin-bottom: 0.25rem;
    }
    .metric-value {
        color: #17324d;
        font-size: 1.55rem;
        font-weight: 800;
        margin-bottom: 0.2rem;
    }
    .metric-desc {
        color: #667788;
        font-size: 0.9rem;
        line-height: 1.45;
    }
    .result-panel {
        padding: 1rem 1.05rem;
        border-radius: 18px;
        background: rgba(255,255,255,0.86);
        border: 1px solid rgba(118, 141, 168, 0.14);
        box-shadow: 0 8px 24px rgba(31, 41, 51, 0.05);
        margin-bottom: 0.8rem;
    }
    .result-title {
        font-size: 1rem;
        font-weight: 700;
        color: #17324d;
        margin-bottom: 0.3rem;
    }
    .workflow-grid {
        display: grid;
        grid-template-columns: repeat(4, minmax(0, 1fr));
        gap: 0.85rem;
        margin-top: 0.5rem;
        margin-bottom: 1rem;
    }
    .workflow-card {
        padding: 0.95rem 0.9rem;
        border-radius: 18px;
        background: rgba(255,255,255,0.88);
        border: 1px solid rgba(118,141,168,0.14);
        box-shadow: 0 8px 24px rgba(31, 41, 51, 0.05);
    }
    .workflow-icon {
        font-size: 1.3rem;
        margin-bottom: 0.35rem;
    }
    .workflow-title {
        font-size: 0.96rem;
        font-weight: 700;
        color: #17324d;
        margin-bottom: 0.2rem;
    }
    .workflow-desc {
        font-size: 0.86rem;
        color: #627486;
        line-height: 1.5;
    }
    .footer-bar {
        margin-top: 2rem;
        padding: 1rem 1.15rem;
        border-radius: 18px;
        background: rgba(255,255,255,0.72);
        border: 1px solid rgba(118,141,168,0.14);
        color: #617386;
        font-size: 0.9rem;
        text-align: center;
    }
    .stButton>button {
        border-radius: 14px;
        border: 0;
        background: linear-gradient(135deg, #183a57, #2f678f);
        color: white;
        font-weight: 700;
        padding-top: 0.7rem;
        padding-bottom: 0.7rem;
        box-shadow: 0 12px 24px rgba(24, 58, 87, 0.18);
    }
    .stButton>button:hover {
        background: linear-gradient(135deg, #16324b, #285a7e);
    }
    [data-testid="stDataFrame"] {
        background: rgba(255,255,255,0.80);
        border-radius: 18px;
        border: 1px solid rgba(118,141,168,0.14);
        overflow: hidden;
    }
    @media (max-width: 900px) {
        .workflow-grid {
            grid-template-columns: 1fr 1fr;
        }
    }
</style>
""",
        unsafe_allow_html=True,
    )


def hero(title: str, subtitle: str, chips: list[str] | None = None, kicker: str | None = None) -> None:
    chip_html = ""
    if chips:
        chip_html = "<div class='chip-row'>" + "".join(
            f"<span class='chip'>{chip}</span>" for chip in chips
        ) + "</div>"
    kicker_html = f"<div class='hero-kicker'>{kicker}</div>" if kicker else ""
    st.markdown(
        f"""
<div class="hero-card">
    {kicker_html}
    <div class="hero-title">{title}</div>
    <p class="hero-subtitle">{subtitle}</p>
    {chip_html}
</div>
""",
        unsafe_allow_html=True,
    )


def section_card(title: str, body: str) -> None:
    st.markdown(
        f"""
<div class="section-card">
    <div class="section-title">{title}</div>
    <div class="muted-text">{body}</div>
</div>
""",
        unsafe_allow_html=True,
    )


def metric_card(label: str, value: str, desc: str) -> None:
    st.markdown(
        f"""
<div class="metric-card">
    <div class="metric-label">{label}</div>
    <div class="metric-value">{value}</div>
    <div class="metric-desc">{desc}</div>
</div>
""",
        unsafe_allow_html=True,
    )


def result_hint(title: str, body: str) -> None:
    st.markdown(
        f"""
<div class="result-panel">
    <div class="result-title">{title}</div>
    <div class="muted-text">{body}</div>
</div>
""",
        unsafe_allow_html=True,
    )


def workflow_steps(steps: list[tuple[str, str, str]]) -> None:
    cards = "".join(
        f"""
<div class="workflow-card">
    <div class="workflow-icon">{icon}</div>
    <div class="workflow-title">{title}</div>
    <div class="workflow-desc">{desc}</div>
</div>
"""
        for icon, title, desc in steps
    )
    st.markdown(f"<div class='workflow-grid'>{cards}</div>", unsafe_allow_html=True)


def footer_note(module_name: str) -> None:
    st.markdown(
        f"""
<div class="footer-bar">
    当前模块：{module_name} ｜ 图像处理学习平台 Streamlit 课程作品版 ｜ 建议记录参数变化与实验现象，便于后续整理课程报告。
</div>
""",
        unsafe_allow_html=True,
    )


def render_home_page() -> None:
    hero(
        "图像处理学习平台",
        "将传统视觉方法、神经网络反向传播、CNN 训练与 ResNet 对比整合到统一界面，"
        "帮助你从原理理解、参数调节和结果观察三个角度完成课程学习与作品展示。",
        ["课程作品版", "交互式实验", "传统方法 + 深度学习"],
        kicker="COURSE PROJECT",
    )

    col1, col2 = st.columns(2)
    with col1:
        section_card(
            "项目目标",
            "用 Web 交互方式组织课程实验，对比传统方法与深度学习方法，"
            "通过图表和表格提升结果可读性，并为后续部署为课程作品链接做准备。",
        )
    with col2:
        section_card(
            "建议学习路径",
            "建议按“反向传播演示 → HOG + BoW + SVM → CNN 训练与测试 → ResNet 深度对比”的顺序体验，"
            "这样更容易形成从基本原理到复杂模型的完整知识链路。",
        )

    a, b, c = st.columns(3)
    with a:
        metric_card("实验模块", "4", "涵盖传统方法、神经网络原理、卷积网络训练和残差网络对比。")
    with b:
        metric_card("主要形式", "交互式", "每个模块都支持参数设置、图表观察和结果分析。")
    with c:
        metric_card("当前定位", "课程作品", "兼顾学习演示、实验记录与后续线上部署。")

    st.subheader("模块概览")
    overview = pd.DataFrame(
        [
            ["反向传播演示", "理解前向传播、损失函数、梯度和参数更新"],
            ["HOG + BoW + SVM", "理解传统特征工程和机器学习分类流程"],
            ["CNN 训练与测试", "观察卷积网络在真实数据上的训练表现"],
            ["ResNet 对比", "比较网络深度、预训练和性能之间的关系"],
        ],
        columns=["模块", "学习重点"],
    )
    st.dataframe(overview, use_container_width=True, hide_index=True)

    result_hint("开始使用", "通过左侧导航切换实验页。每个页面左侧是参数区，右侧是图表、表格和结果说明。")
    workflow_steps(
        [
            ("①", "理解原理", "先从反向传播模块理解神经网络最基本的数值传播过程。"),
            ("②", "观察特征", "在 HOG + BoW + SVM 模块中体会传统特征工程思路。"),
            ("③", "训练模型", "在 CNN 模块中观察真实训练、损失曲线和混淆矩阵。"),
            ("④", "完成对比", "在 ResNet 模块中分析深度、预训练和微调方式的影响。"),
        ]
    )
    footer_note("首页")


def render_backprop_page() -> None:
    hero(
        "神经网络反向传播演示",
        "把一次完整的“前向传播 → 计算损失 → 反向传播 → 参数更新”拆开展示，"
        "帮助你看清每一个中间量是怎么得到的。",
        ["原理演示", "可调激活函数", "逐步结果展示"],
        kicker="BACKPROPAGATION",
    )
    workflow_steps(
        [
            ("①", "输入参数", "设置输入值、目标值以及隐藏层的初始权重。"),
            ("②", "前向传播", "计算隐藏层激活值和最终预测值。"),
            ("③", "反向传播", "根据损失函数反推出各层梯度。"),
            ("④", "更新参数", "观察一次梯度下降后的权重和损失变化。"),
        ]
    )

    with st.expander("本页面在做什么", expanded=True):
        result_hint(
            "实验步骤",
            "1. 输入两个数值作为网络输入。<br>"
            "2. 设定隐藏层初始权重、激活函数和学习率。<br>"
            "3. 点击按钮后，查看一次完整反向传播的数值过程。<br>"
            "4. 重点观察不同激活函数和学习率对梯度与损失的影响。",
        )

    left, right = st.columns([1, 1.4])
    with left:
        section_card("参数设置", "左侧用于设置输入、目标值、激活函数、学习率和隐藏层初始权重。")
        x1 = st.number_input("输入 x1", value=0.5)
        x2 = st.number_input("输入 x2", value=0.8)
        target = st.number_input("目标值", value=1.0)
        activation_name = st.selectbox("激活函数", ["Sigmoid", "Tanh", "ReLU", "Leaky ReLU"])
        learning_rate = st.slider("学习率", 0.01, 1.0, 0.1, 0.01)

        st.markdown("**隐藏层初始权重**")
        w1 = st.number_input("w1", value=0.2)
        w2 = st.number_input("w2", value=-0.4)
        w3 = st.number_input("w3", value=0.7)
        w4 = st.number_input("w4", value=0.3)
        run_btn = st.button("执行一次前向与反向传播", type="primary", use_container_width=True)

    with right:
        section_card("结果区", "右侧会依次展示实验概览、前向传播、反向传播、参数更新和损失变化图。")
        if run_btn:
            overview, forward_report, backward_report, update_report, fig = run_backprop_demo(
                x1, x2, target, w1, w2, w3, w4, learning_rate, activation_name
            )
            st.markdown(overview)
            col_a, col_b = st.columns(2)
            with col_a:
                st.markdown(forward_report)
            with col_b:
                st.markdown(backward_report)
            st.markdown(update_report)
            st.pyplot(fig, use_container_width=True)
        else:
            result_hint("等待运行", "先在左侧设置参数，然后点击按钮执行一次完整的反向传播演示。")
    footer_note("反向传播演示")


def render_hog_page() -> None:
    hero(
        "HOG + Bag of Words + SVM",
        "展示传统图像分类的完整流程：先提取局部 HOG 特征，再构造视觉词袋，"
        "最后使用 SVM 完成分类。",
        ["传统视觉", "真实小数据集训练", "HOG 特征分析"],
        kicker="CLASSICAL VISION",
    )
    workflow_steps(
        [
            ("①", "提取 HOG", "从局部区域中提取梯度方向特征。"),
            ("②", "构造词袋", "使用聚类把局部特征离散成视觉词。"),
            ("③", "训练 SVM", "将每张图像表示为 BoW 直方图并进行分类。"),
            ("④", "分析结果", "通过混淆矩阵和样本预测观察分类表现。"),
        ]
    )

    tab_train, tab_upload = st.tabs(["真实训练", "上传图片 HOG 分析"])

    with tab_train:
        left, right = st.columns([1, 1.5])
        with left:
            section_card("实验参数", "调整视觉词袋大小、HOG 方向数和 SVM 参数，观察传统方法性能如何变化。")
            vocab_size = st.slider("词袋大小", 4, 32, 12, 1)
            svm_c = st.slider("SVM C", 0.1, 5.0, 1.0, 0.1)
            orientations = st.slider("HOG orientations", 4, 12, 9, 1)
            train_btn = st.button("开始真实训练", type="primary", use_container_width=True)

            result_hint(
                "建议关注",
                "词袋大小变化后，分类效果是否明显变化。<br>"
                "HOG orientation 增加后，特征是否更细致。<br>"
                "SVM 的 C 参数变化后，分类边界是否更敏感。",
            )
        with right:
            if train_btn:
                with st.spinner("正在运行 HOG + BoW + SVM 训练..."):
                    summary, fig_hog, fig_result, sample_df = train_hog_bow_svm(vocab_size, svm_c, orientations)
                st.markdown(summary)
                col1, col2 = st.columns(2)
                with col1:
                    result_hint("HOG 可视化", "观察局部梯度方向的分布情况，理解 HOG 如何表征图像边缘结构。")
                    st.pyplot(fig_hog, use_container_width=True)
                with col2:
                    result_hint("词袋与混淆矩阵", "左侧直方图表示图像在视觉词空间中的分布，右侧矩阵展示类别混淆情况。")
                    st.pyplot(fig_result, use_container_width=True)
                st.dataframe(sample_df, use_container_width=True, hide_index=True)
            else:
                result_hint("等待运行", "点击左侧按钮后，这里会显示真实训练结果、混淆矩阵和测试样本预测。")

    with tab_upload:
        section_card("上传图片分析", "上传任意图片后，可以单独查看其 HOG 特征可视化结果。")
        uploaded_file = st.file_uploader("上传一张图片", type=["png", "jpg", "jpeg", "bmp"])
        orientations_upload = st.slider("上传图片 HOG orientations", 4, 12, 9, 1, key="hog_upload_orient")
        if uploaded_file is not None:
            image = Image.open(io.BytesIO(uploaded_file.read()))
            st.image(image, caption="上传图片", width=280)
            if st.button("分析上传图片", use_container_width=True):
                summary, fig = analyze_uploaded_image(image, orientations_upload)
                st.markdown(summary)
                st.pyplot(fig, use_container_width=True)
    footer_note("HOG + BoW + SVM")


def render_cnn_page() -> None:
    hero(
        "CNN 训练与测试",
        "当前页面已经接入真实训练流程，使用离线可用的手写数字数据集帮助你观察卷积网络的收敛过程。",
        ["真实训练", "卷积网络", "混淆矩阵分析"],
        kicker="CONVOLUTIONAL NETWORK",
    )
    workflow_steps(
        [
            ("①", "设定参数", "调整 epoch、学习率、优化器和激活函数。"),
            ("②", "开始训练", "模型在离线 digits 数据集上进行真实训练。"),
            ("③", "观察曲线", "通过训练损失和混淆矩阵查看收敛与分类效果。"),
            ("④", "分析误差", "通过测试样本预测结果定位常见误判。"),
        ]
    )

    left, right = st.columns([1, 1.5])
    with left:
        section_card("训练参数", "调整 epoch、学习率、优化器、激活函数和 batch size，观察训练行为如何改变。")
        epochs = st.slider("Epoch", 1, 15, 5, 1)
        learning_rate = st.slider("学习率", 0.0005, 0.1, 0.01, 0.0005, format="%.4f")
        batch_size = st.selectbox("Batch size", [16, 32, 64, 128], index=1)
        optimizer_name = st.selectbox("优化器", ["SGD", "SGD + Momentum", "Adam"], index=2)
        activation_name = st.selectbox("激活函数", ["ReLU", "Sigmoid", "Tanh", "Leaky ReLU"], index=0)
        train_btn = st.button("开始真实训练", type="primary", use_container_width=True)

        result_hint(
            "建议关注",
            "不同优化器的收敛速度差异。<br>"
            "激活函数变化后测试精度是否变化。<br>"
            "batch size 调整后训练稳定性是否改变。",
        )
    with right:
        if train_btn:
            with st.spinner("正在训练 CNN 模型..."):
                summary, fig, sample_df = train_lenet_digits(
                    epochs, learning_rate, batch_size, optimizer_name, activation_name
                )
            st.markdown(summary)
            result_hint("训练结果", "先看训练损失是否下降，再结合混淆矩阵判断模型是否把某些数字混淆在一起。")
            st.pyplot(fig, use_container_width=True)
            st.dataframe(sample_df, use_container_width=True, hide_index=True)
        else:
            result_hint("等待运行", "左侧设置参数后点击按钮，这里会显示真实训练结果、混淆矩阵和测试样本预测。")
    footer_note("CNN 训练与测试")


def render_resnet_page() -> None:
    hero(
        "不同深度 ResNet 性能对比",
        "真实运行 ResNet18、ResNet34 和 ResNet50 的小规模评测，观察模型深度、预训练和微调方式对结果的影响。",
        ["深度对比", "预训练开关", "自动结果解释"],
        kicker="RESNET COMPARISON",
    )
    workflow_steps(
        [
            ("①", "选择设置", "决定是否使用预训练权重以及微调方式。"),
            ("②", "统一训练", "让不同深度模型在相同条件下进行评测。"),
            ("③", "横向比较", "查看准确率、训练时间和推理速度差异。"),
            ("④", "解释现象", "结合自动生成的说明分析为什么更深不一定更好。"),
        ]
    )

    left, right = st.columns([1, 1.6])
    with left:
        section_card("对比参数", "可以切换是否使用预训练、选择微调方式，并通过 epoch 和学习率控制实验强度。")
        use_pretrained = st.checkbox("使用预训练权重", value=True)
        fine_tune_mode = st.radio("微调方式", ["冻结主干", "微调全部层"], index=0)
        optimizer_name = st.selectbox("优化器", ["SGD", "SGD + Momentum", "Adam"], index=2)
        epochs = st.slider("Epoch", 1, 10, 3, 1)
        learning_rate = st.slider("学习率", 0.0001, 0.01, 0.001, 0.0001, format="%.4f")
        batch_size = st.selectbox("Batch size", [16, 32, 64], index=1)
        run_btn = st.button("开始真实对比", type="primary", use_container_width=True)

        result_hint(
            "建议关注",
            "更深网络是否一定更准。<br>"
            "预训练在小数据集上是否一定更有优势。<br>"
            "冻结主干和微调全部层的结果是否一致。",
        )

    with right:
        if run_btn:
            with st.spinner("正在运行 ResNet 对比实验..."):
                df, fig, summary = compare_resnets(
                    use_pretrained, optimizer_name, epochs, learning_rate, batch_size, fine_tune_mode
                )
            result_hint("对比结果", "建议先看结果表，再结合图中的训练曲线和自动解释理解为什么某个模型表现更好。")
            st.dataframe(df, use_container_width=True, hide_index=True)
            st.pyplot(fig, use_container_width=True)
            st.markdown(summary)
        else:
            result_hint("等待运行", "左侧设置参数后点击按钮，这里会显示不同深度 ResNet 的真实评测结果。")
    footer_note("ResNet 对比")


def main() -> None:
    inject_custom_styles()
    with st.sidebar:
        st.markdown("## 导航")
        st.caption("选择一个实验模块开始体验")
        page = st.radio(
            "选择页面",
            [
                "首页",
                "反向传播演示",
                "HOG + BoW + SVM",
                "CNN 训练与测试",
                "ResNet 对比",
            ],
        )
        st.markdown("---")
        st.markdown(
            """
<div class="section-card" style="background: rgba(255,255,255,0.10); border: 1px solid rgba(255,255,255,0.12); box-shadow: none;">
    <div class="section-title" style="color:#f7fbff;">当前版本</div>
    <div class="muted-text" style="color:rgba(247,251,255,0.82);">
        Streamlit 课程作品版<br>支持传统方法、CNN 与 ResNet 实验展示。
    </div>
</div>
""",
            unsafe_allow_html=True,
        )

    if page == "首页":
        render_home_page()
    elif page == "反向传播演示":
        render_backprop_page()
    elif page == "HOG + BoW + SVM":
        render_hog_page()
    elif page == "CNN 训练与测试":
        render_cnn_page()
    else:
        render_resnet_page()


if __name__ == "__main__":
    main()
