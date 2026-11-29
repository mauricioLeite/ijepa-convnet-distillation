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
relatório e rodada de reprodução) concluídas. Saídas finais:

- tabelas CSV: `results/tables/20261122T200321Z/` (a regeneração
  `20261122T204323Z` é idêntica byte a byte);
- figuras do relatório: `results/figures/20261129T191119Z/` (6 PNGs; o
  `tsne_coords.npz` do painel t-SNE fica em
  `results/figures/20261129T003958Z/`);
- tabelas LaTeX do relatório: `results/latex/20261129T004646Z/` (11 `.tex` e
  `numbers.txt`).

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
  50 épocas, batch 256.** Benchmarks em `results/benchmark/` (batch 256,
  bf16): no estudante pequeno, o passo de C leva 2,59 s contra 0,16 s do de
  B, dominado pelo professor (cerca de 101 img/s a 224 px). A projeção, 26,5 h
  de GPU de treino, cabia no limite de 50 h; o medido foi 25,68 h (campanha,
  pilotos e grade; `numbers.txt` da pasta LaTeX final).
- **P3, learning rate: 2e-3 para B e C.** Grade de 20 épocas no estudante
  pequeno, seed 0, 100% dos dados (runs `*_e20_pilot__*` e `*_e20_grid__*` em
  `results/runs/`), `knn_val` na época 20:

  | lr | B | C | média |
  |---|---:|---:|---:|
  | 5e-4 | 0,8571 | 0,8997 | 0,8784 |
  | 1e-3 | 0,8728 | 0,9093 | 0,8910 |
  | 2e-3 | 0,8815 | 0,9179 | **0,8997** |
  | 4e-3 | 0,8478 | 0,9231 | 0,8855 |

  Regra fixada antes do ponto 4e-3: maior média; diferença menor que 0,2 p.p.
  é empate, decidido pelo melhor B e depois pelo menor lr. 2e-3 vence 1e-3
  por 0,86 p.p. Acima de 2e-3 os métodos divergem: C ainda melhora em 4e-3 e
  B piora.

O registro detalhado de cada execução (comando, duração, números
conferidos) é nota local em `docs/`. No repositório, a proveniência está em
`results/execucoes.jsonl` (uma linha por execução de script, com commit e
estado do código), no `run.json` e no `train.log` de cada run e nos logs de
console de `results/campaign_logs/`, `results/pilot_logs/` e
`results/grid_logs/`.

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
`benchmark/`, `tables/<stamp>/`, `figures/<stamp>/`, `latex/<stamp>/`, logs
e `execucoes.jsonl`. A avaliação final no teste é
`results/tables/20261122T200321Z/`.

## Estrutura do código

```text
src/        código importável; pasta simples, não instalável, sem __init__.py
  protocol.py  provenance.py  dataset/  models/  training/  evaluation/
scripts/    únicos pontos de entrada (únicos com argparse e __main__)
tests/      test_<módulo>.py, test_scripts.py, test_run_all.py, test_export_tables.py, test_integration.py
artifacts/  insumos versionados (índices, SHA256SUMS, svm_params.json, campaign.csv)
docs/       notas locais (especificação, planos, decisões, registro), fora do Git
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
`docker compose exec app ...` a partir de `code/`. Para refazer a campanha
num clone sem misturar com os resultados versionados, use a seção
"Reproduzir a partir de um clone limpo".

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
| 16 | `python scripts/export_tables.py --tables results/tables/<stamp> --benchmark results/benchmark/inference_20261101T183518Z.json --campaign artifacts/campaign.csv` | `results/latex/<stamp>/` (11 `.tex` e `numbers.txt`) |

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
  com código 1 e imprime o comando de `resume.py`, com um aviso: os runs
  versionados em `results/runs/` não trazem `final.pt` nem `last.pt` e, num
  clone, aparecem como incompletos. Não os retome; reproduza numa raiz nova.
- Neste repositório os passos 2 e 3 saem com código 3, porque os índices, o
  `SHA256SUMS` e os `.pt` já estão presentes. Num clone os `.pt` faltam:
  `save_inits.py` sem argumentos os gera num temporário, confere contra o
  `SHA256SUMS` versionado e só então copia (código 0); hash divergente é
  erro (código 1) e nada é copiado.
- `export_tables.py` lê só arquivos versionados: os CSVs, o JSON de
  benchmark, o manifesto e os runs de `--runs` (padrão `results/runs/`), de
  onde vêm a grade de lr e os custos de treino. A única constante externa é
  o custo de pré-treino do I-JEPA citado no artigo (1.200 GPU-h).

## Reproduzir a partir de um clone limpo

Refaz a campanha numa raiz nova, `repro/` (ignorada pelo Git), sem tocar nos
resultados versionados. `MO433_RESULTS_DIR` e `MO433_FEATURES_DIR` desviam
para lá runs, features, probes, tabelas, figuras e logs. A raiz precisa
ficar dentro de `code/`, a única pasta montada no contêiner. Na RTX 5060 Ti
da campanha, `u50` levou cerca de 7 h e `u100` cerca de 14 h; extração,
probes e diagnósticos, menos de 1 h.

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

# raiz de reprodução para todos os comandos seguintes (bash ou zsh)
repro() { docker compose exec -e MO433_RESULTS_DIR=repro/results -e MO433_FEATURES_DIR=repro/features app "$@"; }

# 20 treinos; lr explícito, porque o default de train.py é 1e-3
repro bash scripts/run_all.sh --stage u50 --lr 2e-3 --epochs 50
repro bash scripts/run_all.sh --stage u100 --lr 2e-3 --epochs 50

# manifesto novo: os run_id trazem carimbos novos
repro python scripts/make_campaign.py --out repro/campaign.csv

# features, C/γ, probes e diagnósticos
repro bash scripts/run_all.sh --stage extract --campaign repro/campaign.csv
repro python scripts/probe.py select --campaign repro/campaign.csv --out repro/svm_params.json
repro bash scripts/run_all.sh --stage probes --campaign repro/campaign.csv --svm-params repro/svm_params.json
repro bash scripts/run_all.sh --stage diagnose --campaign repro/campaign.csv

# tabelas, figuras e LaTeX; <tabelas> é a pasta que aggregate.py imprime
repro python scripts/aggregate.py --campaign repro/campaign.csv --split test
repro python scripts/plot.py --tables repro/results/tables/<tabelas> --campaign repro/campaign.csv
repro python scripts/export_tables.py --tables repro/results/tables/<tabelas> --benchmark results/benchmark/inference_20261101T183518Z.json --campaign artifacts/campaign.csv --runs results/runs

# comparação com a campanha (sem saída = iguais)
for f in main gap by_seed; do cmp repro/results/tables/<tabelas>/$f.csv results/tables/20261122T200321Z/$f.csv; done
```

- Acrescente `--dry-run` a qualquer `run_all.sh` para ver os comandos sem
  executar nada: 10 por etapa de treino, 26 por etapa de avaliação; em
  `extract`, os runs são lidos de `repro/results/runs/`. Para sessões longas,
  acrescente `-d` ao `docker compose exec` da função, que libera o terminal;
  o log fica em `repro/results/run_all_<stamp>.log`.
- `run_all.sh` treina sem tag, como a campanha. Não use `--tag repro`: runs
  com tag ficam fora do manifesto, e `repro` já é a tag do run versionado
  da rodada de reprodução.
- Se um treino for interrompido, rode de novo o mesmo comando `repro ...`; o
  `resume.py` sugerido para um run de `repro/results/runs/` é o caminho
  certo. Não siga a sugestão para runs de `results/runs/` (aparece se o
  comando rodar sem as variáveis): os versionados não têm checkpoints.
- `repro/svm_params.json` deve repetir `linear_C` 0,1, `rbf_C` 10 e
  `rbf_gamma` `scale` de `artifacts/svm_params.json`; o `encoder_id` de
  referência muda com o carimbo.
- `per_run.csv` e `diagnostics_test.csv` trazem `encoder_id` (com carimbo) e
  `created_at`, por isso diferem por construção; a comparação usa `main.csv`,
  `gap.csv` e `by_seed.csv`.
- No `export_tables.py`, os CSVs são os novos e a grade de lr e os custos
  vêm dos runs versionados (`--campaign artifacts/campaign.csv --runs
  results/runs`), porque a grade não é refeita e o tempo de relógio depende
  da máquina. Com CSVs iguais, os 11 `.tex` devem sair iguais aos de
  `results/latex/20261129T004646Z/` (`numbers.txt` difere na linha que
  registra a pasta de tabelas). Com `--campaign repro/campaign.csv`
  e os runs de `repro/`, o script sai com erro se a grade não tiver sido
  refeita.

Opcionais, porque refazem decisões e não resultados (passos 4, 5, 7 e 8 do
mapa, com `repro` no lugar de `docker compose exec app`):

- `compare_teacher_norm.py` (P1);
- `benchmark.py --what inference ...` e `--what train ...` (P2);
- pilotos (`train.py --epochs 20 --tag pilot`, lr 1e-3) e grade
  (`--tag grid` com `--lr 5e-4`, `2e-3` e `4e-3`), B e C no estudante
  pequeno, seed 0 (P3); cerca de 4,4 h de GPU.

## Regenerar figuras e tabelas do relatório sem GPU

Sem treinar, sem features e sem checkpoints, só com arquivos versionados:

```bash
docker compose exec app python scripts/aggregate.py --campaign artifacts/campaign.csv --split test
docker compose exec app python scripts/plot.py --tables results/tables/20261122T200321Z --campaign artifacts/campaign.csv --tsne-coords results/figures/20261129T003958Z/tsne_coords.npz
docker compose exec app python scripts/export_tables.py --tables results/tables/20261122T200321Z --benchmark results/benchmark/inference_20261101T183518Z.json --campaign artifacts/campaign.csv
```

Cada comando cria uma pasta nova com carimbo UTC em `results/tables/`,
`results/figures/` e `results/latex/`; as anteriores ficam intactas. O que
deve bater, com `<tabelas>`, `<figuras>` e `<latex>` as pastas novas:

```bash
for f in results/tables/20261122T200321Z/*.csv; do cmp "$f" results/tables/<tabelas>/$(basename "$f"); done
(cd results/figures/20261129T191119Z && sha256sum *.png) | (cd results/figures/<figuras> && sha256sum -c)
diff -r results/latex/20261129T004646Z results/latex/<latex>
```

- `aggregate.py`: os 5 CSVs iguais byte a byte aos da avaliação final. Lê só
  o manifesto, o `config.json` dos runs e os CSVs de `results/probes/`.
- `plot.py --tsne-coords`: as 6 PNGs com o mesmo sha256 das figuras do
  relatório. O painel t-SNE vem das coordenadas salvas; o `.npz` não é
  regravado. Sem features e sem `--tsne-coords`, grava só as 5 figuras dos
  CSVs, avisa que o t-SNE foi pulado e sai com código 0. Com features locais
  (passo 11, que exige os `final.pt`), recalcula o t-SNE e grava
  `tsne_coords.npz`. Use o mesmo manifesto que gerou as tabelas; tabelas de
  outro split ou de outros encoders são recusadas.
- `export_tables.py`: `diff -r` vazio, inclusive `numbers.txt`, desde que
  os argumentos sejam os mesmos (ele registra os caminhos de entrada).

## Critério de reprodução

Rodada feita depois da campanha, sem repetir a campanha inteira (custaria o
orçamento de novo):

- Treino integral de B pequeno, seed 0, 100%, lr 2e-3, 50 épocas
  (`results/runs/vicreg_small_u100_s0_lr2e-03_e50_repro__20261122T204421Z`):
  `metrics.csv` idêntico ao do run da campanha
  (`vicreg_small_u100_s0_lr2e-03_e50__20261117T200826Z`) nas 50 épocas, em
  todas as colunas exceto `timestamp` e `time_s`; loss final
  17,681714554907572 e `knn_val` 0,9157 nos dois.
- Num clone limpo: `save_inits.py` gerou um `SHA256SUMS` idêntico ao
  versionado, e `make_fixed_indices.py --out-dir` gerou `splits.npz`,
  `unlabeled50.npz` e `rbf_cap10k.npz` iguais aos versionados em todas as
  chaves.
- `aggregate.py` sobre os probes salvos: os 5 CSVs iguais byte a byte
  (`results/tables/20261122T204323Z/` = `20261122T200321Z/`). As figuras de
  `results/figures/20261129T191119Z/` têm o mesmo sha256 das do relatório, e
  os 11 `.tex` de `results/latex/20261129T004646Z/` são iguais aos do
  relatório, exceto a linha de comentário de origem.
- Não reexecutados: os outros 19 treinos, a extração de features, a seleção
  de C/γ, os probes e os diagnósticos.

Regra:

- **Ambiente de referência:** NVIDIA GeForce RTX 5060 Ti 16 GB, driver
  617.42, CUDA 13.0, PyTorch 2.14.1+cu130 (campo `env` dos JSONs de
  `results/benchmark/`; o `run.json` de cada run grava `torch` e `device`),
  com a imagem deste `Dockerfile` e o `uv.lock`. Nele, a reprodução exige
  `main.csv`, `gap.csv` e `by_seed.csv` iguais byte a byte (`cmp`).
- **Outro hardware ou driver:** kernels CUDA diferentes podem mudar os bits
  do treino, e a igualdade não é esperada. Critério declarado aqui, sem rodada
  feita fora da referência: cada `mean` de `main.csv` a no máximo 2 desvios
  entre seeds (`std` da referência) ou 0,5 p.p., o que for maior, e
  `gap_mean` de `gap.csv` positivo nas 48 células, como na referência
  (+1,08 a +5,98 p.p.).

## Testes

```bash
docker compose exec app pytest -q -m "not slow"
docker compose exec app pytest -q -m gpu
```

Marcadores: `gpu` (exige CUDA), `data` (exige EuroSAT em `data/`), `slow`
(minutos ou mais). A suíte rápida coleta 258 dos 268 testes (10 `slow` ficam
de fora). Num clone, rode antes o `save_inits.py`: sem os `.pt` de
inicialização, os testes que os leem falham.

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
