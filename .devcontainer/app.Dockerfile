FROM python:3.12-slim

# Ferramentas de sistema uteis dentro do devcontainer:
#  - git: integracao de source control do VS Code
#  - curl / ca-certificates: rede e TLS
#  - build-essential: caso alguma dependencia precise compilar
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        git \
        curl \
        ca-certificates \
        build-essential \
    && rm -rf /var/lib/apt/lists/*

# uv: copiado da imagem oficial (versao fixada para builds reproduziveis)
COPY --from=ghcr.io/astral-sh/uv:0.9.5 /uv /uvx /bin/

# - UV_PROJECT_ENVIRONMENT: venv fora do bind mount, usado pelo postCreateCommand
# - UV_PYTHON_DOWNLOADS=never: usa o Python 3.12 da imagem em vez de baixar outro
# - UV_LINK_MODE=copy: cache e venv ficam em filesystems diferentes
ENV UV_PROJECT_ENVIRONMENT=/venv \
    UV_PYTHON_DOWNLOADS=never \
    PATH="/venv/bin:$PATH" \
    UV_LINK_MODE=copy

WORKDIR "/mc433 - Projeto Final"
