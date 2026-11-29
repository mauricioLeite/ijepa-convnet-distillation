# MO433 — Distilação de representações não supervisionadas

Estudo A/B/C/D no EuroSAT (27 mil imagens, 64×64, 10 classes, fora do
ImageNet): estudante convnet aleatório (A), o mesmo estudante treinado por
VICReg (B), o mesmo estudante distilado do I-JEPA por cosseno (C) e o
professor congelado (D). Dois tamanhos de estudante, ablação com 50% e 100%
dos dados não rotulados e probes k-NN/SVM em 1%, 10%, 50% e 100% dos rótulos.
Especificação, planos e registro de execuções ficam em `docs/`, que é uma
pasta de notas locais fora do Git (`.git/info/exclude`): um clone não a traz.
O que um leitor do clone precisa dessas notas está resumido neste README.

Python, uv e todas as dependências executam dentro do contêiner Docker; não
é necessário instalá-los no host.

## Estado atual

Construção (etapas 0–5), fase E (experimentos, E3–E12) e fase R (insumos do
relatório e rodada de reprodução) concluídas.

Implementado, por etapa:

| etapa | `src/` | `scripts/` |
|---|---|---|
| 0 | `dataset/` (splits, transformações, loaders), `models/teacher.py` | — |
| 1 | `protocol.py`, `provenance.py`, `training/config.py`, `training/run_dir.py` | — |
| 2 | subconjuntos fixos, `models/student.py`, `models/projectors.py` | `fetch_teacher.py`, `make_fixed_indices.py`, `save_inits.py` |
| 3 | `evaluation/` `preprocessing`, `features`, `extract`, `probes`, `diagnostics` | `extract.py`, `probe.py`, `diagnose.py`, `compare_teacher_norm.py` |
| 4 | `training/loop.py`, `vicreg.py`, `distill.py` | `train.py`, `resume.py`, `benchmark.py` |
| 5 | `evaluation/aggregate.py`, `evaluation/plots.py` | `make_campaign.py`, `aggregate.py`, `plot.py`, `run_all.sh` |
| R | `evaluation/latex_tables.py` | `export_tables.py` |

`tests/` tem um `test_<módulo>.py` por módulo de `src/`, `test_scripts.py`
(smoke dos scripts por subprocesso), `test_run_all.py`,
`test_export_tables.py` e `test_integration.py` (B e C de ponta a ponta na
GPU).

Professor: `facebook/ijepa_vith14_1k` na revisão
`f157467ea509bc356ff9f61fd3c0d840eec5e04e` (`protocol.TEACHER_REVISION`),
features de 1280 dimensões pela média dos patch tokens a 224 px. O checkpoint
do Hugging Face foi convertido da chave `encoder` do checkpoint oficial
(segundo o conversor), ou seja, é o encoder de contexto, não o encoder alvo
avaliado no artigo; os números do artigo não são diretamente comparáveis.

Decisões tomadas nas paradas P1–P3, antes da campanha:

- **P1, normalização do professor: `imagenet`**, em D e nos alvos de C. O
  `preprocessor_config.json` publicado usa média/desvio 0,5 (padrão do
  conversor); o treino original usou as estatísticas ImageNet.
  `compare_teacher_norm.py` comparou as duas no val (k-NN cosseno, k = 20,
  100% dos rótulos de treino): 91,08% com ImageNet, 90,12% com 0,5. Regra
  fixada antes: vence o maior k-NN em val; com diferença menor que 0,5 p.p.,
  fica `imagenet`. A diferença foi de 0,96 p.p.
- **P2, orçamento: professor online, sem cache de views nem de alvos,
  50 épocas, batch 256.** Benchmarks medidos na campanha (batch 256,
  bf16): no estudante pequeno, o passo de C leva 2,59 s contra 0,16 s do de
  B, dominado pelo professor (cerca de 101 img/s a 224 px). A projeção, 26,5 h
  de GPU de treino, cabia no limite de 50 h; o medido foi 25,68 h (campanha,
  pilotos e grade).
- **P3, learning rate: 2e-3 para B e C.** Grade de 20 épocas no estudante
  pequeno, seed 0, 100% dos dados (pilotos e grade, passo 8 do mapa),
  `knn_val` na época 20, medidos na campanha:

  | lr | B | C | média |
  |---|---:|---:|---:|
  | 5e-4 | 0,8571 | 0,8997 | 0,8784 |
  | 1e-3 | 0,8728 | 0,9093 | 0,8910 |
  | 2e-3 | 0,8815 | 0,9179 | **0,8997** |
  | 4e-3 | 0,8478 | 0,9231 | 0,8855 |

  Regra fixada antes do ponto 4e-3: maior média; diferença menor que 0,2 p.p.
  é empate, decidido pelo melhor B e depois pelo menor lr. 2e-3 vence 1e-3
  por 0,86 p.p. Acima de 2e-3 os métodos divergem: C ainda melhora em 4e-3 e
  B piora. O default de `train.py` continua 1e-3 (`protocol.LR`): o lr da
  campanha é passado explicitamente nos comandos.

O registro detalhado de cada execução (comando, duração, números
conferidos) é nota local em `docs/`. Os scripts gravam a proveniência em
`results/` (não versionado): `results/execucoes.jsonl` (uma linha por
execução de script, com commit e estado do código), o `run.json` e o
`train.log` de cada run e o log de cada `run_all.sh`.

Artefatos versionados em `artifacts/`:

- `splits.npz`: índices de train/val/test (absolutos no EuroSAT) e dos
  subconjuntos rotulados `frac{0.01,0.10,0.50,1.00}_draw{0,1,2}` (relativos
  ao treino). Nunca regenerar.
- `unlabeled50.npz` (9.180 imagens, condição 50%) e `rbf_cap10k.npz` (teto
  de 10.000 do SVM RBF), relativos ao treino.
- `inits/SHA256SUMS`: hashes das inicializações pareadas
  `init_{size}_{seed}.pt` (os `.pt` ficam fora do Git).

Gerados nos passos 10 e 12 do mapa, fora do Git:

- `campaign.csv` (passo 10): manifesto da campanha com 26 encoders
  (10 VICReg, 10 distilação, 5 aleatórios, 1 professor).
- `svm_params.json` (passo 12): C/γ congelados, escolhidos por CV no B
  pequeno, seed 0, 100% dos dados. Resultado esperado: `linear_C` 0,1,
  `rbf_C` 10, `rbf_gamma` `scale`.

| split | imagens |
|---|---|
| train | 18360 |
| val | 3240 |
| test | 5400 |

Os scripts gravam as saídas em `results/`, fora do Git:
`runs/<run_id>/`, `probes/`, `benchmark/`, `tables/<stamp>/`,
`figures/<stamp>/`, `latex/<stamp>/`, logs e `execucoes.jsonl`. As features
ficam em `features/`, também fora do Git.

Duas saídas finais, as usadas no relatório, são versionadas:

- `results/tables/20261122T200321Z/`: os 5 CSVs da avaliação final
  (`per_run.csv`, `by_seed.csv`, `main.csv`, `gap.csv` e
  `diagnostics_test.csv`);
- `results/figures/20261129T003958Z/tsne_coords.npz`: as coordenadas do
  painel t-SNE.

Com elas, as figuras do relatório são redesenhadas sem GPU, features nem
checkpoints. O manifesto sai das 5 primeiras colunas de
`diagnostics_test.csv`, idêntico byte a byte ao da campanha:

```bash
cut -d, -f1-5 results/tables/20261122T200321Z/diagnostics_test.csv > artifacts/campaign.csv
docker compose exec app python scripts/plot.py --tables results/tables/20261122T200321Z --tsne-coords results/figures/20261129T003958Z/tsne_coords.npz
```

A pasta nova `results/figures/<stamp>/` repete byte a byte as 5 figuras do
relatório (`ablation_grid.png`, `gap_vs_params.png`,
`label_efficiency_small.png`, `label_efficiency_large.png` e
`tsne_panel.png`); `label_efficiency.png` também sai, mas não entra no
relatório. Apague esse `artifacts/campaign.csv` antes de refazer a campanha:
`make_campaign.py` sai com código 3 se o arquivo já existe.

## Estrutura do código

```text
src/        código importável; pasta simples, não instalável, sem __init__.py
  protocol.py  provenance.py  dataset/  models/  training/  evaluation/
scripts/    únicos pontos de entrada (únicos com argparse e __main__)
tests/      test_<módulo>.py, test_scripts.py, test_run_all.py, test_export_tables.py, test_integration.py
artifacts/  insumos versionados (índices, SHA256SUMS); recebe campaign.csv e svm_params.json gerados
results/    saídas geradas pelos scripts, fora do Git (exceto as duas saídas finais do relatório)
docs/       notas locais (especificação, planos, decisões, registro), fora do Git
```

- `src/` não é pacote instalável. Entra no caminho do Python só por
  `PYTHONPATH: /workspace/src` no `docker-compose.yml` e por
  `pythonpath = ["src"]` em `[tool.pytest.ini_options]` do `pyproject.toml`.
  Imports sem prefixo: `from dataset.splits import load_splits`.
- Constantes do protocolo só em `src/protocol.py`; o que varia entre runs só
  nos argumentos de `scripts/train.py` (`TrainArgs`).
- Scripts rodam como `docker compose exec app python scripts/<nome>.py`, a
  partir da raiz do repositório. Cada execução vira uma linha em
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
- Opcional: VS Code com a extensão Dev Containers (veja "Dev Container no
  VS Code").

Não é necessário instalar CUDA Toolkit, Python, uv ou bibliotecas Python no
host. O driver NVIDIA e a integração da GPU com Docker continuam sendo
responsabilidades do host. A configuração atual solicita GPU obrigatoriamente.
Veja a [documentação de GPU no Compose](https://docs.docker.com/compose/how-tos/gpu-support/)
e a [compatibilidade de drivers CUDA](https://docs.nvidia.com/deploy/cuda-compatibility/minor-version-compatibility.html).

## Iniciar pelo terminal

Execute os comandos na raiz do repositório:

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

## Dev Container no VS Code

Abra a raiz do repositório no VS Code e execute **Dev Containers: Reopen in
Container**. O Dev Container usa o mesmo Dockerfile e serviço Compose do
terminal, com `/opt/venv/bin/python` como interpretador.

## Mapa de execução

Ordem completa, como foi executada na fase E. Todos os comandos são
`docker compose exec app ...` a partir da raiz do repositório. Para refazer
a campanha num clone, use a seção "Reproduzir a partir de um clone limpo".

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
| 15 | `python scripts/plot.py --tables results/tables/<stamp> --campaign artifacts/campaign.csv` | `results/figures/<stamp>/` (6 PNGs e `tsne_coords.npz`) |
| 16 | `python scripts/export_tables.py --tables results/tables/<stamp> --benchmark results/benchmark/inference_<carimbo>.json --campaign artifacts/campaign.csv`, com o JSON do passo 5 | `results/latex/<stamp>/` (11 `.tex` e `numbers.txt`) |

Paradas para decisão, sem as quais o passo seguinte não começa (resultado
em "Estado atual"):

- **P1** depois do passo 4: normalização do professor.
- **P2** depois do passo 7: orçamento e regime do professor.
- **P3** depois do passo 8: learning rate e épocas da campanha.

Observações:

- `run_all.sh` aceita `--dry-run` (só imprime os comandos), nas etapas
  `extract`, `probes` e `diagnose` aceita `--campaign <csv>` e, em `probes`,
  `--svm-params <json>` (padrão `artifacts/svm_params.json`). Roda um
  comando por vez, sob lock em `results/run_all.lock`, e grava
  `results/run_all_<stamp>.log` (dentro de `MO433_RESULTS_DIR`, se definida).
- Se `train.py` encontra um run incompleto com a mesma configuração, sai
  com código 1 e imprime o comando de `resume.py`.
- O passo 2 sai com código 3, porque os índices já estão versionados. Os
  `.pt` do passo 3 ficam fora do Git, e num clone faltam: `save_inits.py`
  sem argumentos os gera num temporário, confere contra o
  `SHA256SUMS` versionado e só então copia (código 0); hash divergente é
  erro (código 1) e nada é copiado.
- `export_tables.py` lê os CSVs de `aggregate.py`, o JSON de benchmark de
  inferência do passo 5 (`--benchmark`, obrigatório), o manifesto e os runs
  de `--runs` (padrão `results/runs/`), de onde vêm a grade de lr e os
  custos de treino. A grade sai dos pilotos e da grade do passo 8 (runs com
  tag `pilot` e `grid`); sem eles, o script sai com erro. A única constante externa é
  o custo de pré-treino do I-JEPA citado no artigo (1.200 GPU-h).

## Reproduzir a partir de um clone limpo

Um clone traz de `results/` só as duas saídas finais do relatório, então a
campanha é refeita direto em
`results/` e `features/` (fora do Git), com os caminhos padrão de
`artifacts/`: `make_campaign.py` grava `artifacts/campaign.csv`,
`probe.py select` grava `artifacts/svm_params.json`, e `run_all.sh`,
`aggregate.py`, `plot.py` e `export_tables.py` os leem por padrão. Na RTX
5060 Ti da campanha, `u50` levou cerca de 7 h e `u100` cerca de 14 h;
extração, probes e diagnósticos, menos de 1 h.

```bash
# contêiner (veja "Iniciar pelo terminal" para UID/GID diferentes de 1000)
docker compose up -d --build

# professor na revisão fixa, no cache do Hugging Face (volume model-cache)
docker compose exec app python scripts/fetch_teacher.py

# EuroSAT em data/ pelo torchvision (os scripts também baixam quando falta)
docker compose exec app python -c "from torchvision.datasets import EuroSAT; ds = EuroSAT(root='data', download=True); print(len(ds))"

# inicializações: recria os .pt, confere contra o SHA256SUMS e só então copia
docker compose exec app python scripts/save_inits.py
docker compose exec app sh -c "cd artifacts/inits && sha256sum -c SHA256SUMS"

# atalho para os comandos seguintes (bash ou zsh)
app() { docker compose exec app "$@"; }

# passos 5 e 8: benchmark de inferência, pilotos e grade de lr (só para o LaTeX)
app python scripts/benchmark.py --what inference --encoders random_small random_large teacher --batch 256
for m in vicreg distill; do app python scripts/train.py --method $m --size small --seed 0 --epochs 20 --tag pilot; done
for lr in 5e-4 2e-3 4e-3; do for m in vicreg distill; do app python scripts/train.py --method $m --size small --seed 0 --epochs 20 --lr $lr --tag grid; done; done

# 20 treinos; lr explícito, porque o default de train.py é 1e-3
app bash scripts/run_all.sh --stage u50 --lr 2e-3 --epochs 50
app bash scripts/run_all.sh --stage u100 --lr 2e-3 --epochs 50

# manifesto: artifacts/campaign.csv
app python scripts/make_campaign.py

# features, C/γ (artifacts/svm_params.json), probes e diagnósticos
app bash scripts/run_all.sh --stage extract
app python scripts/probe.py select --campaign artifacts/campaign.csv
app bash scripts/run_all.sh --stage probes
app bash scripts/run_all.sh --stage diagnose

# tabelas, figuras e LaTeX; <tabelas> é a pasta que aggregate.py imprime e
# <carimbo> o do JSON de benchmark do passo 5
app python scripts/aggregate.py --campaign artifacts/campaign.csv --split test
app python scripts/plot.py --tables results/tables/<tabelas> --campaign artifacts/campaign.csv
app python scripts/export_tables.py --tables results/tables/<tabelas> --benchmark results/benchmark/inference_<carimbo>.json --campaign artifacts/campaign.csv
```

- Os passos 5 e 8 (cerca de 4,4 h de GPU para pilotos e grade) são
  obrigatórios para as tabelas LaTeX: `export_tables.py` exige
  `--benchmark` e sai com erro sem a grade de lr completa em
  `results/runs/`. Para só os CSVs e as figuras, podem ser pulados.
- Acrescente `--dry-run` a qualquer `run_all.sh` para ver os comandos sem
  executar nada: 10 por etapa de treino, 26 por etapa de avaliação. Num
  clone limpo, o dry-run de `extract`, `probes` e `diagnose` exige um
  manifesto: `artifacts/campaign.csv` (depois de `make_campaign.py`) ou
  outro via `--campaign`. Para
  sessões longas, acrescente `-d` ao `docker compose exec` da função, que
  libera o terminal; o log fica em `results/run_all_<stamp>.log`.
- `run_all.sh` treina sem tag, como a campanha. Não acrescente `--tag`:
  runs com tag ficam fora do manifesto (as tags `pilot` e `grid` são só do passo
  8).
- Se um treino for interrompido, rode de novo o mesmo comando; `train.py`
  imprime o `resume.py` do run incompleto.
- `artifacts/svm_params.json` deve trazer `linear_C` 0,1, `rbf_C` 10 e
  `rbf_gamma` `scale`; o `encoder_id` de referência traz o carimbo do run
  novo.
- `plot.py` sem `--tsne-coords` recalcula o t-SNE a partir das features do
  passo 11 e grava `tsne_coords.npz` junto das 6 PNGs. Use o mesmo
  manifesto que gerou as tabelas; tabelas de outro split ou de outros
  encoders são recusadas.
- Compare `main.csv` e `gap.csv` com o "Critério de reprodução".
  `per_run.csv` e `diagnostics_test.csv` trazem `encoder_id` (com carimbo)
  e `created_at`, que mudam a cada execução.

Opcionais, porque refazem decisões e não resultados (passos 4 e 7 do mapa):

- `compare_teacher_norm.py` (P1);
- `benchmark.py --what train ...` (P2).

## Critério de reprodução

Regra:

- **Ambiente de referência:** NVIDIA GeForce RTX 5060 Ti 16 GB, driver
  617.42, CUDA 13.0, PyTorch 2.14.1+cu130 (o `run.json` de cada run grava
  `torch` e `device`), com a imagem deste `Dockerfile` e o `uv.lock`. Nele,
  o treino repete os bits (um treino refeito repetiu o `metrics.csv` da
  campanha em todas as colunas exceto as de tempo), e a reprodução exige
  que `main.csv` e `gap.csv` repitam as médias e os desvios entre seeds
  reportados no relatório, nas casas decimais publicadas.
- **Outro hardware ou driver:** kernels CUDA diferentes podem mudar os bits
  do treino, e a igualdade não é esperada. Critério declarado aqui, sem rodada
  feita fora da referência: cada `mean` de `main.csv` a no máximo 2 desvios
  entre seeds (`std` reportado no relatório) ou 0,5 p.p., o que for maior,
  e `gap_mean` de `gap.csv` positivo nas 48 células, como no relatório
  (+1,08 a +5,98 p.p.).

## Testes

```bash
docker compose exec app pytest -q -m "not slow"
docker compose exec app pytest -q -m gpu
```

Marcadores: `gpu` (exige CUDA), `data` (exige EuroSAT em `data/`), `slow`
(minutos ou mais). A suíte rápida deixa de fora os 10 testes `slow`. Sem
CUDA, exclua também os testes `gpu`: `pytest -q -m "not slow and not gpu"`. Num
clone, 1 teste dela é pulado: o de `tests/test_export_tables.py` que confere
as tabelas de custo contra as entradas da campanha, porque os runs e o
benchmark de `results/` não são versionados. Rode antes o `save_inits.py`: sem os `.pt` de
inicialização, os testes que os leem falham.

## Conferir dados e índices

Ler os índices versionados, sem baixar dados nem gravar nada:

```bash
docker compose exec app python -c "from dataset.splits import load_splits; s, subsets = load_splits(); print({k: len(v) for k, v in s.items()}); print({k: len(v) for k, v in subsets.items()})"
```

Baixar o EuroSAT para `data/` (os scripts também o baixam quando
falta):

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
Alterar um `.py` não exige reconstrução. Após alterar dependências,
atualize o lock dentro do contêiner e reconstrua:

```bash
docker compose exec app uv lock
docker compose up -d --build
```

- Toda a raiz do repositório é montada em `/workspace`: código, `data/`,
  `artifacts/`, `results/` e `features/` persistem no host.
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
