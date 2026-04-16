# Streamlit 部署说明

## 本地运行

```bash
pip install -r requirements.txt
streamlit run streamlit_app.py
```

默认本地地址：

- `http://127.0.0.1:8501`

## 提交到 GitHub 前

建议确认以下文件已存在：

- `streamlit_app.py`
- `requirements.txt`
- `.streamlit/config.toml`
- `runtime.txt`
- `README.md`
- `.gitignore`

建议不要提交以下内容：

- 本地缓存目录 `__pycache__/`
- 训练权重与中间结果
- 本地数据文件
- 课程原始文档、临时锁文件

## Streamlit Community Cloud

1. 将项目推送到 GitHub 仓库  
2. 登录 Streamlit Community Cloud  
3. 创建新应用并选择对应仓库  
4. Main file path 选择 `streamlit_app.py`  
5. 等待平台自动安装依赖并启动

## Hugging Face Spaces

如果选择 Streamlit SDK，可直接复用本项目结构：

- 入口：`streamlit_app.py`
- 依赖：`requirements.txt`
- Python 版本：`runtime.txt`

## 部署建议

- 若线上运行较慢，可适当减小默认 `epoch`
- ResNet 模块在 CPU 环境中会比本地 GPU 慢得多
- 如需保存密钥，写入 `.streamlit/secrets.toml`，不要提交到仓库
