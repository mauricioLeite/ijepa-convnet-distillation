# syntax=docker/dockerfile:1
FROM python:3.12-slim-bookworm

COPY --from=ghcr.io/astral-sh/uv:0.9.5 /uv /uvx /usr/local/bin/

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    UV_PYTHON_DOWNLOADS=never \
    UV_LINK_MODE=copy \
    PATH="/opt/venv/bin:$PATH" \
    TORCH_HOME=/home/vscode/.cache/torch \
    HF_HOME=/home/vscode/.cache/huggingface

RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates git libgomp1 \
    && rm -rf /var/lib/apt/lists/*

ARG USER_UID=1000
ARG USER_GID=1000
RUN groupadd --gid "$USER_GID" vscode \
    && useradd --uid "$USER_UID" --gid "$USER_GID" --create-home --shell /bin/bash vscode \
    && mkdir -p /workspace /home/vscode/.cache \
    && chown -R vscode:vscode /workspace /home/vscode/.cache

WORKDIR /workspace
COPY pyproject.toml uv.lock ./
# The lockfile includes the PyTorch CUDA wheels and their NVIDIA libraries.
# The environment lives outside the directory mounted by Compose.
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-dev --no-install-project \
    && chown -R vscode:vscode /opt/venv

COPY --chown=vscode:vscode . .
USER vscode
CMD ["sleep", "infinity"]
