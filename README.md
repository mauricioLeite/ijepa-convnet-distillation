# MO433 — Distilação de representações não supervisionadas

Estudo A/B/C/D no EuroSAT (27 mil imagens, 64×64, 10 classes, fora do
ImageNet): estudante convnet aleatório (A), o mesmo estudante treinado por
VICReg (B), o mesmo estudante distilado do I-JEPA por cosseno (C) e o
professor congelado (D). Dois tamanhos de estudante, ablação com 50% e 100%
dos dados não rotulados e probes k-NN/SVM em 1%, 10%, 50% e 100% dos rótulos.
Especificação em `docs/plano_projeto.md`; planos de implementação em
`docs/plans/`.

Python, uv e todas as dependências executam dentro do contêiner Docker; não
é necessário instalá-los no host.

## Estado atual

Construção (etapas 0–5 de `docs/plans/00-indice.md`) e fase E (E3–E12)
concluídas. Falta a fase R: insumos do relatório e rodada de reprodução
(`docs/plans/08-fase-r-relatorio.md`).

Implementado, por etapa:

| etapa | `src/` | `scripts/` |
|---|---|---|
| 0 | `dataset/` (splits, transformações, loaders), `models/teacher.py` | — |
| 1 | `protocol.py`, `provenance.py`, `training/config.py`, `training/run_dir.py` | — |
| 2 | subconjuntos fixos, `models/student.py`, `models/projectors.py` | `fetch_teacher.py`, `make_fixed_indices.py`, `save_inits.py` |
| 3 | `evaluation/` `preprocessing`, `features`, `extract`, `probes`, `diagnostics` | `extract.py`, `probe.py`, `diagnose.py`, `compare_teacher_norm.py` |
| 4 | `training/loop.py`, `vicreg.py`, `distill.py` | `train.py`, `resume.py`, `benchmark.py` |
| 5 | `evaluation/aggregate.py`, `evaluation/plots.py` | `make_campaign.py`, `aggregate.py`, `plot.py`, `run_all.sh` |

`tests/` tem um `test_<módulo>.py` por módulo de `src/`, `test_scripts.py`
(smoke dos scripts por subprocesso), `test_run_all.py` e
`test_integration.py` (B e C de ponta a ponta na GPU).

Professor: `facebook/ijepa_vith14_1k` na revisão
`f157467ea509bc356ff9f61fd3c0d840eec5e04e` (`protocol.TEACHER_REVISION`),
features de 1280 dimensões pela média dos patch tokens a 224 px. O checkpoint
do Hugging Face é o encoder de contexto, não o encoder alvo avaliado no
artigo (ressalva em `docs/decisoes/teacher_norm.md`).

Decisões registradas em `docs/decisoes/`:

- **P1**, normalização do professor: `imagenet` (`teacher_norm.md`).
- **P2**, orçamento: professor online, sem cache, 50 épocas, batch 256
  (`budget.md`).
- **P3**, learning rate: 2e-3 para B e C, escolhido pela média do `knn_val`
  na grade 5e-4/1e-3/2e-3/4e-3 de 20 épocas (`lr_grid.md`).

`docs/decisoes/LOG.md` registra cada execução da fase E (comando, duração,
números conferidos), incluindo a pasta de tabelas e figuras da avaliação
final.

Artefatos versionados em `artifacts/`:

- `splits.npz`: índices de train/val/test (absolutos no EuroSAT) e dos
  subconjuntos rotulados `frac{0.01,0.10,0.50,1.00}_draw{0,1,2}` (relativos
  ao treino). Nunca regenerar.
- `unlabeled50.npz` (9.180 imagens, condição 50%) e `rbf_cap10k.npz` (teto
  de 10.000 do SVM RBF), relativos ao treino.
- `inits/SHA256SUMS`: hashes das inicializações pareadas
  `init_{size}_{seed}.pt` (os `.pt` ficam fora do Git).
- `svm_params.json`: C/γ congelados, escolhidos por CV no B pequeno, seed 0,
  100% dos dados: `linear_C` 0,1, `rbf_C` 10, `rbf_gamma` `scale`.
- `campaign.csv`: manifesto da campanha com 26 encoders (10 VICReg,
  10 distilação, 5 aleatórios, 1 professor).

| split | imagens |
|---|---|
| train | 18360 |
| val | 3240 |
| test | 5400 |

Saídas da campanha em `results/`, versionadas exceto checkpoints (`*.pt`) e
features: `runs/<run_id>/` (sem `last.pt`/`final.pt`), `probes/`,
`benchmark/`, `tables/<stamp>/`, `figures/<stamp>/`, logs e
`execucoes.jsonl`. A avaliação final no teste usa a pasta
`results/tables/<stamp>/` registrada na linha E12 de `LOG.md`.

## Estrutura do código

```text
src/        código importável; pasta simples, não instalável, sem __init__.py
  protocol.py  provenance.py  dataset/  models/  training/  evaluation/
scripts/    únicos pontos de entrada (únicos com argparse e __main__)
tests/      test_<módulo>.py, test_scripts.py, test_run_all.py, test_integration.py
artifacts/  insumos versionados (índices, SHA256SUMS, svm_params.json, campaign.csv)
docs/       plano_projeto.md, plans/, decisoes/
```

- `src/` não é pacote instalável. Entra no caminho do Python só por
  `PYTHONPATH: /workspace/src` no `docker-compose.yml` e por
  `pythonpath = ["src"]` em `[tool.pytest.ini_options]` do `pyproject.toml`.
  Imports sem prefixo: `from dataset.splits import load_splits`.
- Constantes do protocolo só em `src/protocol.py`; o que varia entre runs só
  nos argumentos de `scripts/train.py` (`TrainArgs`).
- Scripts rodam como `docker compose exec app python scripts/<nome>.py`, a
  partir de `code/`. Cada execução vira uma linha em
  `results/execucoes.jsonl`.
- Nada é sobrescrito. Se a saída pedida já existe, o script não faz nada e
  sai com **código 3** ("já existe"); `scripts/run_all.sh` trata 3 como
  "pular". Para regenerar, mova a saída antes:
  `docker compose exec app python -c "from provenance import supersede; supersede('<caminho>')"`
  (vai para `<pasta>/_superseded/<nome>__<stamp>`).
- Cada treino vive em `results/runs/<run_id>/` (`config.json` imutável,
  `run.json`, `train.log`, `metrics.csv`, `last.pt`, `final.pt`, `tb/`). O
  `run_id` traz método, tamanho, fração não rotulada, seed, lr, épocas, tag e
  carimbo UTC.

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

## Mapa de execução

Ordem completa, como foi executada na fase E. Todos os comandos são
`docker compose exec app ...` a partir de `code/`. O registro de cada passo
(datas, durações, números) está em `docs/decisoes/LOG.md`.

| passo | comando | produz |
|---|---|---|
| 1 | `python scripts/fetch_teacher.py` | snapshot do professor na revisão fixa, no cache do Hugging Face |
| 2 | `python scripts/make_fixed_indices.py` | `artifacts/unlabeled50.npz`, `artifacts/rbf_cap10k.npz` (e `splits.npz` só se ausente) |
| 3 | `python scripts/save_inits.py` e `sh -c "cd artifacts/inits && sha256sum -c SHA256SUMS"` | `artifacts/inits/init_{size}_{seed}.pt` e `SHA256SUMS` |
| 4 | `python scripts/compare_teacher_norm.py` | `features/teacher_{imagenet,half}/` (train, val) e tabela de diagnósticos; **parada P1** |
| 5 | `python scripts/benchmark.py --what inference --encoders random_small random_large teacher --batch 256` | `results/benchmark/inference_<stamp>.json` |
| 6 | `python scripts/extract.py --kind random --size <size> --seed <seed> --splits train val test` e `python scripts/probe.py run --encoder-id random_<size>_s<seed> --split val` | features de A e `results/probes/random_*_val_prelim.csv` |
| 7 | `python scripts/benchmark.py --what train --size small --steps 20`, o mesmo com `--size large` e com `--size small --unlabeled-frac 0.5` | `results/benchmark/train_<size>_u<frac>_<stamp>.json`; **parada P2** |
| 8 | `python scripts/train.py --method vicreg --size small --seed 0 --epochs 20 --tag pilot` (idem `--method distill`), depois `--lr 5e-4`, `2e-3` e `4e-3` com `--tag grid` | pilotos e grade de lr em `results/runs/`; **parada P3** |
| 9 | `bash scripts/run_all.sh --stage u50 --lr 2e-3 --epochs 50` e `bash scripts/run_all.sh --stage u100 --lr 2e-3 --epochs 50` | 20 runs (B e C × 3 seeds pequeno + 2 grande × 2 condições) |
| 9a | `python scripts/resume.py results/runs/<run_id>` | retomada de um run interrompido, a partir de `last.pt` |
| 10 | `python scripts/make_campaign.py` | `artifacts/campaign.csv` (26 encoders) |
| 11 | `bash scripts/run_all.sh --stage extract` | features train/val/test dos 26 encoders em `features/` |
| 12 | `python scripts/probe.py select --campaign artifacts/campaign.csv` | `artifacts/svm_params.json` |
| 13 | `bash scripts/run_all.sh --stage probes` e `bash scripts/run_all.sh --stage diagnose` | `results/probes/<encoder_id>_test.csv` e `_test_diagnostics.csv` |
| 14 | `python scripts/aggregate.py --campaign artifacts/campaign.csv --split test` | `results/tables/<stamp>/` |
| 15 | `python scripts/plot.py --tables results/tables/<stamp> --campaign artifacts/campaign.csv` | `results/figures/<stamp>/` |

Paradas para decisão, sem as quais o passo seguinte não começa:

- **P1** depois do passo 4: normalização do professor
  (`docs/decisoes/teacher_norm.md`).
- **P2** depois do passo 7: orçamento e regime do professor
  (`docs/decisoes/budget.md`).
- **P3** depois do passo 8: learning rate e épocas da campanha
  (`docs/decisoes/lr_grid.md`).

Observações:

- `run_all.sh` aceita `--dry-run` (só imprime os comandos) e, nas etapas
  `extract`, `probes` e `diagnose`, `--campaign <csv>`. Roda um comando por
  vez, sob lock em `results/run_all.lock`, e grava
  `results/run_all_<stamp>.log`.
- Se `train.py` encontra um run incompleto com a mesma configuração, sai
  com código 1 e imprime o comando de `resume.py`.
- Neste repositório os passos 2 e 3 saem com código 3, porque os índices e o
  `SHA256SUMS` já estão versionados. Num clone novo os `.pt` faltam; recrie
  fora do destino e confira o hash:
  `python scripts/save_inits.py --out-dir /tmp/inits`, copie
  `/tmp/inits/init_*.pt` para `artifacts/inits/` e rode o `sha256sum -c` do
  passo 3.
- `probe.py run --split test` exige `--svm-params`; `run_all.sh --stage probes`
  já passa `--svm-params artifacts/svm_params.json`.

## Regenerar tabelas e figuras a partir dos artefatos salvos

Sem treinar nem rodar probes:

```bash
docker compose exec app python scripts/aggregate.py --campaign artifacts/campaign.csv --split test
docker compose exec app python scripts/plot.py --tables results/tables/<stamp> --campaign artifacts/campaign.csv
```

`<stamp>` é a pasta criada pelo `aggregate.py`. Cada execução cria uma pasta
nova com carimbo UTC em `results/tables/` e `results/figures/`; as
anteriores ficam intactas.

- `aggregate.py` lê só o manifesto, o `config.json` dos runs e os CSVs de
  `results/probes/`, todos versionados; roda num clone limpo.
- `plot.py` lê também as features de A, B e C (pequeno, seed 0, 100% dos
  dados) e D para o t-SNE. `features/` fica fora do Git, então num clone novo
  é preciso extraí-las antes (passo 11), o que exige os checkpoints
  `final.pt` dos runs, também fora do Git. Use o mesmo manifesto que gerou
  as tabelas; tabelas de outro split ou de outros encoders são recusadas.

## Testes

```bash
docker compose exec app pytest -q -m "not slow"
docker compose exec app pytest -q -m gpu
```

Marcadores: `gpu` (exige CUDA), `data` (exige EuroSAT em `data/`), `slow`
(minutos ou mais).

## Conferir dados e índices

Ler os índices versionados, sem baixar dados nem gravar nada:

```bash
docker compose exec app python -c "from dataset.splits import load_splits; s, subsets = load_splits(); print({k: len(v) for k, v in s.items()}); print({k: len(v) for k, v in subsets.items()})"
```

Baixar o EuroSAT para `data/` (os scripts e o notebook também o baixam
quando falta):

```bash
docker compose exec app python -c "from torchvision.datasets import EuroSAT; ds = EuroSAT(root='data', download=True); print(len(ds))"
```

Ler um batch do teste com a transformação de avaliação (os loaders exigem
`num_workers` maior que zero):

```bash
docker compose exec app python -c "from dataset.loaders import supervised_loader; x, y = next(iter(supervised_loader('test', num_workers=2))); print(x.shape, y.shape)"
```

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
