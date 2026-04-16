# 图像处理学习平台

一个面向课程学习与实验展示的 Streamlit Web 应用，用于对比传统图像处理方法与深度学习方法。

## 项目内容

- `HOG + BoW + SVM`
  展示传统图像分类流程，包括 HOG 特征提取、视觉词袋构建与 SVM 分类
- `反向传播演示`
  通过极小神经网络分步骤展示前向传播、损失计算、梯度传播与参数更新
- `CNN 训练与测试`
  基于离线手写数字数据集完成真实训练，并展示训练曲线、混淆矩阵和样本预测
- `ResNet 对比`
  对比 `ResNet18 / ResNet34 / ResNet50` 在不同设置下的准确率、训练时间与推理耗时

## 技术栈

- `Streamlit`
- `PyTorch`
- `scikit-learn`
- `scikit-image`
- `Matplotlib`
- `Pandas / NumPy`

## 项目结构

```text
CV-homeworkA5/
├─ .streamlit/
│  └─ config.toml
├─ app/
│  ├─ pages/
│  │  ├─ backprop_demo.py
│  │  ├─ cnn_lenet.py
│  │  ├─ hog_bow_svm.py
│  │  ├─ home.py
│  │  └─ resnet_compare.py
│  └─ utils/
│     └─ plot_fonts.py
├─ assets/
├─ checkpoints/
├─ data/
├─ models/
├─ reports/
├─ training/
├─ .gitignore
├─ DEPLOYMENT.md
├─ README.md
├─ requirements.txt
├─ runtime.txt
└─ streamlit_app.py
```

## 本地运行

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 启动 Streamlit

```bash
streamlit run streamlit_app.py
```

默认本地访问地址：

- `http://127.0.0.1:8501`

## 部署文件

项目已经包含基本部署所需文件：

- `streamlit_app.py`
  Streamlit 主入口
- `.streamlit/config.toml`
  Streamlit 主题和服务配置
- `requirements.txt`
  Python 依赖清单
- `runtime.txt`
  Python 版本说明
- `.gitignore`
  Git 忽略规则

更详细的部署步骤见 `DEPLOYMENT.md`。

## 当前状态

### 已完成

- Streamlit 课程作品版主界面
- 反向传播模块分步骤演示
- HOG + BoW + SVM 真实小数据集训练
- CNN 真实训练流程
- ResNet 深度对比与自动解释
- 基础部署配置

### 后续可扩展

- 接入 `MNIST`
- 增加上传图片预测
- 增加实验结果导出
- 部署到 Streamlit Community Cloud 或 Hugging Face Spaces

## 提交到 GitHub 时建议保留

- `streamlit_app.py`
- `app/`
- `.streamlit/config.toml`
- `requirements.txt`
- `runtime.txt`
- `README.md`
- `DEPLOYMENT.md`

## 提交到 GitHub 时建议忽略

- `__pycache__/`
- 本地训练缓存和临时文件
- 课程原始文档和 Office 临时文件
- 本地权重、实验输出和敏感配置
