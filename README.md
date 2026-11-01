# MO433 — Distilação de representações não supervisionadas

Ambiente Docker para o código atual do projeto. Python, uv e todas as
dependências Python executam dentro do contêiner; não é necessário instalá-los
no host. O código e os resultados continuam acessíveis na pasta do projeto.

## Estado atual

O PDF propõe comparar um estudante aleatório, um estudante treinado por
aprendizado não supervisionado, o mesmo estudante por distilação e um professor
congelado. O dataset principal é o EuroSAT (27 mil imagens, 64x64, 10 classes,
fora do ImageNet). O STL-10 fica como experimento extra, depois que o pipeline
estiver completo no EuroSAT. O professor é o I-JEPA.

O código existente é o do dataset e o do professor:

- `src/dataset/splits.py`: split estratificado em treino, validação e teste, e
  subconjuntos rotulados de 1%, 10%, 50% e 100% do treino, com três sorteios
  por fração. O teste é separado primeiro (20%); a validação sai do restante
  (15% dele).
- `artifacts/splits.npz`: índices já gerados, que devem ser reutilizados. Os
  índices de `train`, `val` e `test` são absolutos no EuroSAT; os dos
  subconjuntos são relativos ao split de treino.
- `src/dataset/transforms.py`: transformação VICReg do Lightly em 96 px, com duas
  views para a linha B e uma view para a linha C, e a transformação
  determinística de avaliação usada em toda extração de features.
- `src/dataset/loaders.py`: loader não supervisionado, que usa só o treino e
  descarta os rótulos, e loader supervisionado por split, com a transformação
  de avaliação.
- `src/models/teacher.py`: I-JEPA congelado. O `forward` reamostra a entrada para
  224 px e faz a média dos patch tokens, devolvendo um vetor de 1280 dimensões.
- `explore_dataset.ipynb`: exploração inicial do EuroSAT.

| Split | Imagens |
|---|---|
| train | 18360 |
| val | 3240 |
| test | 5400 |

Ainda não implementados: `src/protocol.py`, `src/provenance.py`, estudantes,
projetores, `src/training/`, `src/evaluation/`, `scripts/` e `tests/`.

O professor é `facebook/ijepa_vith14_1k` na revisão
`f157467ea509bc356ff9f61fd3c0d840eec5e04e`. O PDF desaconselha ViT-H/14 pelo
custo computacional, mas o I-JEPA oficial só publica ViT-H e ViT-g. Decisões
já tomadas:

- Normalização do professor: `imagenet`.
- Orçamento: professor online, 50 épocas, batch 256, sem cache.
- Learning rate: pendente (pilotos e grade).

## Estrutura do código

```text
src/        código importável; pasta simples, não instalável, sem __init__.py
  protocol.py  provenance.py  dataset/  models/  training/  evaluation/
scripts/    únicos pontos de entrada (únicos com __main__)
tests/      test_<módulo>.py, test_scripts.py (smoke), test_integration.py (GPU)
artifacts/  insumos versionados: índices fixos, SHA256SUMS dos inits,
            svm_params.json, campaign.csv (manifesto da campanha)
```

- `src/` entra no caminho do Python por `PYTHONPATH: /workspace/src` no
  `docker-compose.yml` e por `pythonpath = ["src"]` em
  `[tool.pytest.ini_options]` do `pyproject.toml`. Os imports são curtos:
  `from dataset.splits import load_splits`, `from training.loop import train_step`.
- Scripts rodam como `docker compose exec app python scripts/<nome>.py`.
- Nada é sobrescrito. Se a saída pedida já existe, o script não faz nada e
  sai com código 3 (`scripts/run_all.sh` trata como "pular"). Para regenerar,
  mova a saída antes:
  `docker compose exec app python -c "from provenance import supersede; supersede('<caminho>')"`
  (vai para `<pasta>/_superseded/`).
- Cada treino vive em `results/runs/<run_id>/` (`config.json` imutável,
  `run.json`, `train.log`, `metrics.csv`, `last.pt`, `final.pt`, `tb/`); o
  `run_id` traz método, tamanho, fração não rotulada, seed, lr, épocas e
  carimbo UTC. Toda execução de script fica em `results/execucoes.jsonl`.

## Requisitos do host

- Docker Engine com Docker Compose.
- GPU NVIDIA compatível com o PyTorch CUDA 13.0, driver compatível e NVIDIA
  Container Toolkit configurado no Docker. Em WSL2, o driver vem do Windows.
- Para notebooks: VS Code com a extensão Dev Containers.

Não é necessário instalar CUDA Toolkit, Python, uv ou bibliotecas Python no
host. O driver NVIDIA e a integração da GPU com Docker continuam sendo
responsabilidades do host. A configuração atual solicita GPU obrigatoriamente.
Veja a [documentação de GPU no Compose](https://docs.docker.com/compose/how-tos/gpu-support/)
e a [compatibilidade de drivers CUDA](https://docs.nvidia.com/deploy/cuda-compatibility/minor-version-compatibility.html).

## Iniciar pelo terminal

Execute os comandos nesta pasta (`code/`):

```bash
docker compose up -d --build
docker compose exec app bash
```

Dentro do contêiner, o diretório de trabalho é `/workspace` e `python` aponta
para `/opt/venv/bin/python`. Para verificar a GPU sem abrir um shell:

```bash
docker compose exec app nvidia-smi
docker compose exec app python -c "import torch; assert torch.cuda.is_available(); x = torch.ones(4, device='cuda'); print((x + x).sum().item(), torch.cuda.get_device_name(0))"
```

Se já tiver `make`, os atalhos são `make up`, `make shell`, `make gpu`,
`make cuda-check`, `make status` e `make down`. `make` é opcional.

O contêiner usa um usuário sem privilégios com UID/GID 1000. Se os IDs do seu
usuário Linux forem diferentes, inicie com:

```bash
LOCAL_UID=$(id -u) LOCAL_GID=$(id -g) docker compose up -d --build
```

Use os mesmos valores ao reconstruir a imagem. Isso mantém os arquivos criados
no diretório montado com o proprietário correto.

## Notebooks no VS Code

1. Abra a pasta `code/` no VS Code.
2. Execute **Dev Containers: Reopen in Container**.
3. Abra `explore_dataset.ipynb` e selecione o ambiente Python
   `/opt/venv/bin/python` como kernel.
4. Execute as células normalmente; o EuroSAT será baixado para `data/`.

O Dev Container usa o mesmo Dockerfile e serviço Compose do terminal. As
extensões Python e Jupyter são instaladas no VS Code remoto; o kernel usa o
`ipykernel` que já está no projeto. Não há servidor JupyterLab nem porta HTTP
publicada. O nome antigo do kernel salvo no notebook não altera a seleção acima.

## Executar o código disponível

Ler os índices existentes, sem baixar dados ou sobrescrever o artefato:

```bash
docker compose exec app python -c "from dataset.splits import load_splits; s, subsets = load_splits(); print({k: len(v) for k, v in s.items()}); print({k: len(v) for k, v in subsets.items()})"
```

Baixar o EuroSAT, caso queira utilizá-lo fora do notebook:

```bash
docker compose exec app python -c "from torchvision.datasets import EuroSAT; ds = EuroSAT(root='data', download=True); print(len(ds))"
```

Ler um batch do split de teste com a transformação de avaliação:

```bash
docker compose exec app python -c "from dataset.loaders import supervised_loader; x, y = next(iter(supervised_loader('test', num_workers=2))); print(x.shape, y.shape)"
```

Os loaders exigem `num_workers` maior que zero.

Para uma cópia do projeto que ainda não tenha `artifacts/splits.npz`,
`python scripts/make_fixed_indices.py` gera os índices que faltam
e nunca regrava os existentes. Reutilize os índices fornecidos para manter a
comparação entre encoders consistente.

## Mapa de execução

Ordem dos scripts, todos como `docker compose exec app ...` a partir de
`code/`.

| passo | comando | produz |
|---|---|---|
| 1 | `python scripts/fetch_teacher.py` | snapshot do professor no cache |
| 2 | `python scripts/make_fixed_indices.py` | `artifacts/unlabeled50.npz`, `artifacts/rbf_cap10k.npz` |
| 3 | `python scripts/save_inits.py` e `sh -c "cd artifacts/inits && sha256sum -c SHA256SUMS"` | inicializações pareadas |
| 4 | `python scripts/compare_teacher_norm.py` | `features/teacher_{imagenet,half}/` |
| 5 | `python scripts/benchmark.py --what inference --encoders random_small random_large teacher --batch 256` | `results/benchmark/inference_<stamp>.json` |
| 6 | `python scripts/extract.py --kind random --size S --seed K --splits train val test` e `python scripts/probe.py run --encoder-id random_S_sK --split val` | features e probes preliminares de A |
| 7 | `python scripts/benchmark.py --what train --size small --steps 20` (e `large`) | custo por passo |
| 8 | `python scripts/train.py --method vicreg\|distill --size small --seed 0 --epochs 20 --tag pilot`, depois `--lr 5e-4\|2e-3 --tag grid` | pilotos e grade de lr |
| 9 | `bash scripts/run_all.sh --stage u50 --lr <lr> --epochs 50` e `--stage u100` | 20 runs em `results/runs/` |
| 10 | `python scripts/resume.py results/runs/<run_id>` | retomada de um run interrompido |
| 11 | `python scripts/make_campaign.py` | `artifacts/campaign.csv` |
| 12 | `bash scripts/run_all.sh --stage extract`, `python scripts/probe.py select --campaign artifacts/campaign.csv`, `bash scripts/run_all.sh --stage probes`, `--stage diagnose` | features, `artifacts/svm_params.json`, probes e diagnósticos no teste |
| 13 | `python scripts/aggregate.py --campaign artifacts/campaign.csv --split test` e `python scripts/plot.py --tables results/tables/<stamp> --campaign artifacts/campaign.csv` | `results/tables/<stamp>/`, `results/figures/<stamp>/` |

Paradas para decisão do usuário: normalização do professor depois do passo 4,
orçamento depois do passo 7 (ambas decididas), learning rate depois do passo 8.
Tabelas e figuras podem ser regeneradas a qualquer momento pelo passo 13, sem
treinar; cada execução cria uma pasta nova com carimbo.

## Testes

```bash
docker compose exec app pytest -q -m "not slow"
docker compose exec app pytest -q -m gpu
```

Marcadores: `gpu` (exige CUDA), `data` (exige EuroSAT em `data/`), `slow`
(minutos ou mais).

## Dependências e persistência

A imagem usa Python 3.12 e `uv sync --locked --no-dev --no-install-project`,
instalando as versões do `uv.lock` e verificando sua consistência com
`pyproject.toml`. O índice CUDA 13.0 já definido no projeto é preservado.
Os wheels fornecem as bibliotecas CUDA necessárias; não há compilação de
extensões CUDA no código atual que exija uma imagem CUDA `devel`.

O ambiente `/opt/venv` fica fora da montagem do código, seguindo a
[orientação de integração do uv com Docker](https://docs.astral.sh/uv/guides/integration/docker/).
Alterar um `.py` ou notebook não exige reconstrução. Após alterar dependências,
atualize o lock dentro do contêiner e reconstrua:

```bash
docker compose exec app uv lock
docker compose up -d --build
```

- Toda esta pasta é montada em `/workspace`: código, notebooks, `data/` e
  `artifacts/` persistem no host.
- O volume `model-cache` preserva os caches do Hugging Face, PyTorch e uv em
  `/home/vscode/.cache` entre recriações do contêiner.
- O primeiro build baixa as dependências, incluindo vários GB de bibliotecas
  PyTorch/CUDA. Downloads de dataset e checkpoint acontecem quando o código
  correspondente é executado, não durante o build.
- A memória compartilhada padrão é 2 GB, configurável com `SHM_SIZE`, por exemplo
  `SHM_SIZE=4gb docker compose up -d`.

Para parar:

```bash
docker compose down
```

Esse comando preserva o cache. `docker compose down -v` também apaga o volume
de cache, mas não os arquivos da pasta do projeto.
