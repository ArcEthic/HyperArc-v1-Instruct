# Training image. Run with a GPU:  docker run --gpus all -v "$PWD:/workspace" hyperarc-v1
FROM python:3.11-slim
ENV PYTHONUNBUFFERED=1 PIP_DISABLE_PIP_VERSION_CHECK=1
WORKDIR /opt/hyperarc
COPY pyproject.toml README.md LICENSE NOTICE ./
COPY src ./src
RUN pip install --no-cache-dir ".[hf,serve,notebook]"
WORKDIR /workspace
ENTRYPOINT ["hyperarc"]
CMD ["train", "--config", "configs/default.env"]
