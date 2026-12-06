.PHONY: help build up down shell sh status gpu cuda-check

help:
	@echo "make build       Build the image with the dependencies in uv.lock"
	@echo "make up          Build and start the environment"
	@echo "make down        Stop the environment and keep data and caches"
	@echo "make shell       Open Bash in the container (alias: make sh)"
	@echo "make status      Show the container status"
	@echo "make gpu         Run nvidia-smi in the container"
	@echo "make cuda-check  Verify a PyTorch operation on the GPU"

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
	docker compose exec app python -c "import torch; assert torch.cuda.is_available(), 'CUDA is unavailable'; x = torch.ones(4, device='cuda'); assert (x + x).sum().item() == 8; print('PyTorch:', torch.__version__, '| CUDA:', torch.version.cuda, '| GPU:', torch.cuda.get_device_name(0))"
