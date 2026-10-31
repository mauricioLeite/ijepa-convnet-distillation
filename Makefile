.PHONY: help build up down shell sh status gpu cuda-check

help:
	@echo "make build       Constrói a imagem com as dependências do uv.lock"
	@echo "make up          Constrói e inicia o ambiente"
	@echo "make down        Para o ambiente, preservando dados e caches"
	@echo "make shell       Abre bash no contêiner (alias: make sh)"
	@echo "make status      Mostra o estado do contêiner"
	@echo "make gpu         Executa nvidia-smi no contêiner"
	@echo "make cuda-check  Valida uma operação PyTorch na GPU"

build:
	docker compose build

up:
	docker compose up -d --build

down:
	docker compose down

shell sh:
	docker compose exec app bash

status:
	docker compose ps

gpu:
	docker compose exec app nvidia-smi

cuda-check:
	docker compose exec app python -c "import torch; assert torch.cuda.is_available(), 'CUDA indisponível'; x = torch.ones(4, device='cuda'); assert (x + x).sum().item() == 8; print('PyTorch:', torch.__version__, '| CUDA:', torch.version.cuda, '| GPU:', torch.cuda.get_device_name(0))"
