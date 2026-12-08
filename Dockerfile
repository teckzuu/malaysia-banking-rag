
FROM python:3.12-slim

WORKDIR /app

# 创建非 root 用户（安全规范）
RUN useradd -m -u 1000 appuser

# 复制依赖清单并安装（使用 CPU 版 PyTorch 体积小、构建极快）
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir torch --index-url https://pytorch.org && \
    pip install --no-cache-dir -r requirements.txt

# 复制项目代码并移交权限
COPY --chown=appuser:appuser . .
USER appuser

# 暴露 Hugging Face Spaces 标准端口 7860
EXPOSE 7860

CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "7860"]
