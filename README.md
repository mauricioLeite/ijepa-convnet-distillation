# MO433 — Unsupervised representation distillation

A/B/C/D study on EuroSAT (27,000 images at 64×64 pixels, 10 classes, outside
ImageNet). A is a randomly initialized student convnet, B is the same student
trained with VICReg, C is the same student distilled from I-JEPA with cosine
loss, and D is the frozen teacher. The study uses two student sizes, an ablation
with 50% and 100% of the unlabeled data, and k-NN and SVM probes with 1%, 10%,
50%, and 100% of the labels.

The specification, plans, and execution log live in `docs/`, a local notes
directory excluded from Git through `.git/info/exclude`. This README summarizes
the information needed to work from a clone.

Python, uv, and all dependencies run inside the Docker container. See
[Host requirements](#host-requirements) for the Docker and GPU setup.

## Current status

Implementation (stages 0–5), phase E (experiments E3–E12), and phase R (report
inputs and reproduction run) are complete.

| Stage | `src/` | `scripts/` |
|---|---|---|
| 0 | `dataset/` (splits, transforms, loaders), `models/teacher.py` | — |
| 1 | `protocol.py`, `provenance.py`, `training/config.py`, `training/run_dir.py` | — |
| 2 | Fixed subsets, `models/student.py`, `models/projectors.py` | `fetch_teacher.py`, `make_fixed_indices.py`, `save_inits.py` |
| 3 | `evaluation/` `preprocessing`, `features`, `extract`, `probes`, `diagnostics` | `extract.py`, `probe.py`, `diagnose.py`, `compare_teacher_norm.py` |
| 4 | `training/loop.py`, `vicreg.py`, `distill.py` | `train.py`, `resume.py`, `benchmark.py` |
| 5 | `evaluation/aggregate.py`, `evaluation/plots.py` | `make_campaign.py`, `aggregate.py`, `plot.py`, `run_all.sh` |
| R | `evaluation/latex_tables.py` | `export_tables.py` |

`tests/` contains one `test_<module>.py` per module in `src/`,
`test_scripts.py` for subprocess smoke tests, `test_run_all.py`,
`test_export_tables.py`, and `test_integration.py` for end-to-end GPU tests
of B and C.

The teacher is `facebook/ijepa_vith14_1k` at revision
`f157467ea509bc356ff9f61fd3c0d840eec5e04e` (`protocol.TEACHER_REVISION`).
It produces 1,280-dimensional features by averaging patch tokens at 224 px.
According to the conversion script, the Hugging Face checkpoint was converted
from the `encoder` key in the official checkpoint. This is the context encoder.
The paper evaluates the target encoder, which prevents a direct comparison of
the reported numbers.

The three decisions made before the campaign were as follows.

- **P1 — Teacher normalization.** Use `imagenet` for D and for C's targets.
  The published `preprocessor_config.json` uses 0.5 for the mean and standard
  deviation, following the converter's default. The original training used
  ImageNet statistics. `compare_teacher_norm.py` compared both on validation
  data using cosine k-NN with k = 20 and 100% of training labels. ImageNet
  reached 91.08% and the 0.5 normalization reached 90.12%. The rule set in
  advance was to choose the higher validation k-NN accuracy and keep
  `imagenet` when the difference was less than 0.5 percentage points. The
  observed difference was 0.96 percentage points.
- **P2 — Training budget.** Run the teacher online without caching views or
  targets, for 50 epochs at a batch size of 256. In the campaign benchmarks
  (batch size 256, bf16), a small-student step took 2.59 s for C and 0.16 s
  for B. The teacher dominated the cost at about 101 images/s at 224 px.
  The projection of 26.5 GPU-hours for training fit within the 50-hour
  limit. The measured total was 25.68 GPU-hours across the campaign, pilots,
  and grid search.
- **P3 — Learning rate.** Use 2e-3 for B and C. The `knn_val` scores below
  were measured at epoch 20 on the small student with seed 0 and 100% of
  the data (pilots and grid search, step 8 of the execution order).

  | Learning rate | B | C | Mean |
  |---|---:|---:|---:|
  | 5e-4 | 0.8571 | 0.8997 | 0.8784 |
  | 1e-3 | 0.8728 | 0.9093 | 0.8910 |
  | 2e-3 | 0.8815 | 0.9179 | **0.8997** |
  | 4e-3 | 0.8478 | 0.9231 | 0.8855 |

  The rule set before the 4e-3 point was to choose the highest mean.
  Differences below 0.2 percentage points were ties, broken first by the
  higher B score and then by the lower learning rate. The mean at 2e-3
  exceeded that at 1e-3 by 0.86 percentage points. At 4e-3, C improved
  further while B declined. The default in `train.py` remains 1e-3
  (`protocol.LR`). Campaign commands pass the learning rate explicitly.

Local notes in `docs/` record each command, its duration, and the verified
numbers. Scripts record provenance in the local `results/` directory.
`results/executions.jsonl` records the commit and working tree state on one line
per script execution. Each run has its own `run.json` and `train.log`, and each
`run_all.sh` invocation produces its own log.

Git tracks these artifacts in `artifacts/`.

- `splits.npz` contains absolute EuroSAT indices for train/val/test and
  training-relative indices for the labeled subsets
  `frac{0.01,0.10,0.50,1.00}_draw{0,1,2}`. Always reuse these indices.
- `unlabeled50.npz` (9,180 images in the 50% condition) and `rbf_cap10k.npz`
  (10,000-image cap for the RBF SVM) contain training-relative indices.
- `inits/SHA256SUMS` contains the hashes of the paired initializations
  `init_{size}_{seed}.pt`. The `.pt` files are local.

Steps 10 and 12 generate two local artifacts.

- `campaign.csv` (step 10) is the campaign manifest for 26 encoders
  (10 VICReg, 10 distilled, 5 random, and 1 teacher).
- `svm_params.json` (step 12) records the fixed C/γ settings selected by
  cross-validation on the small B student with seed 0 and 100% of the data.
  The expected values are `linear_C` 0.1, `rbf_C` 10, and `rbf_gamma` `scale`.

| Split | Images |
|---|---|
| train | 18360 |
| val | 3240 |
| test | 5400 |

Scripts generate local outputs in `results/`, including `runs/<run_id>/`,
`probes/`, `benchmark/`, `tables/<stamp>/`, `figures/<stamp>/`,
`latex/<stamp>/`, the logs, and `executions.jsonl`. Extracted features live
in the local `features/` directory.

Git tracks two final outputs used in the report.

- `results/tables/20261122T200321Z/` contains the five final evaluation CSVs
  (`per_run.csv`, `by_seed.csv`, `main.csv`, `gap.csv`, and
  `diagnostics_test.csv`).
- `results/figures/20261129T003958Z/tsne_coords.npz` contains the t-SNE panel
  coordinates.

These artifacts let you redraw the report figures without a GPU, extracted
features, or checkpoints. The first five columns of `diagnostics_test.csv`
reconstruct the campaign manifest byte for byte.

```bash
cut -d, -f1-5 results/tables/20261122T200321Z/diagnostics_test.csv > artifacts/campaign.csv
docker compose exec app python scripts/plot.py --tables results/tables/20261122T200321Z --tsne-coords results/figures/20261129T003958Z/tsne_coords.npz
```

The new `results/figures/<stamp>/` directory reproduces the five report figures
byte for byte (`ablation_grid.png`, `gap_vs_params.png`,
`label_efficiency_small.png`, `label_efficiency_large.png`, and
`tsne_panel.png`). It also contains `label_efficiency.png`, which the report
omits. Remove this reconstructed `artifacts/campaign.csv` before rerunning
the campaign. `make_campaign.py` exits with code 3 if the file already exists.

## Code structure

```text
src/        importable code in a plain, non-installable directory without __init__.py
  protocol.py  provenance.py  dataset/  models/  training/  evaluation/
scripts/    command-line entry points using argparse and __main__
tests/      test_<module>.py, test_scripts.py, test_run_all.py, test_export_tables.py, test_integration.py
artifacts/  tracked inputs (indices, SHA256SUMS) and generated campaign.csv and svm_params.json
results/    local script outputs, with two tracked report outputs
docs/       local notes including the specification, plans, decisions, and execution log
```

- Load `src/` through `PYTHONPATH: /workspace/src` in `docker-compose.yml`
  or `pythonpath = ["src"]` in `[tool.pytest.ini_options]` in
  `pyproject.toml`. Use imports such as `from dataset.splits import load_splits`.
- `src/protocol.py` defines the protocol constants. `TrainArgs` in
  `scripts/train.py` exposes the settings that vary between training runs.
- From the repository root, run scripts as
  `docker compose exec app python scripts/<name>.py`. Each invocation
  appends one line to `results/executions.jsonl`.
- Scripts protect existing outputs by exiting with **code 3** when the
  requested output already exists. `scripts/run_all.sh` treats code 3 as
  a skip. To regenerate an output, first move it with
  `docker compose exec app python -c "from provenance import supersede; supersede('<path>')"`.
  This moves it to `<directory>/_superseded/<name>__<stamp>`.
- Each training run lives in `results/runs/<run_id>/`, with immutable
  `config.json` alongside `run.json`, `train.log`, `metrics.csv`,
  `last.pt`, `final.pt`, and `tb/`. The `run_id` records the method,
  size, unlabeled fraction, seed, learning rate, epochs, tag, and UTC timestamp.

## Host requirements

- Docker Engine with Docker Compose.
- An NVIDIA GPU compatible with PyTorch built for CUDA 13.0, a compatible
  driver, and NVIDIA Container Toolkit configured for Docker. In WSL2,
  the driver comes from Windows.
- Optional VS Code with the Dev Containers extension. See [Dev Container in
  VS Code](#dev-container-in-vs-code).

The container supplies the required CUDA libraries, Python, uv, and Python
libraries. The host supplies the NVIDIA driver and Docker GPU integration.
The current Compose configuration requires a GPU.
See the [Compose GPU documentation](https://docs.docker.com/compose/how-tos/gpu-support/)
and [CUDA driver compatibility](https://docs.nvidia.com/deploy/cuda-compatibility/minor-version-compatibility.html).

## Start from the terminal

Run these commands from the repository root.

```bash
docker compose up -d --build
docker compose exec app bash
```

Inside the container, the working directory is `/workspace` and `python`
points to `/opt/venv/bin/python`. Check the GPU from the host with these commands.

```bash
docker compose exec app nvidia-smi
docker compose exec app python -c "import torch; assert torch.cuda.is_available(); x = torch.ones(4, device='cuda'); print((x + x).sum().item(), torch.cuda.get_device_name(0))"
```

If you have `make`, you can use `make up`, `make shell`, `make gpu`,
`make cuda-check`, `make status`, and `make down` as shortcuts.

The container uses a non-root user with UID and GID 1000. If your Linux user
has different IDs, start the container with the following environment variables.

```bash
LOCAL_UID=$(id -u) LOCAL_GID=$(id -g) docker compose up -d --build
```

Use the same values when rebuilding the image so that files created in the
mounted directory have the correct owner.

## Dev Container in VS Code

Open the repository root in VS Code and run **Dev Containers: Reopen in
Container**. The Dev Container uses the same Dockerfile and Compose service as
the terminal workflow, with `/opt/venv/bin/python` as the interpreter.

## Execution order

Phase E followed the order below. Prefix each command with
`docker compose exec app` from the repository root. To rerun the campaign
from a clone, see [Reproduce from a clean clone](#reproduce-from-a-clean-clone).

| Step | Command | Output |
|---|---|---|
| 1 | `python scripts/fetch_teacher.py` | Teacher snapshot at the pinned revision in the Hugging Face cache |
| 2 | `python scripts/make_fixed_indices.py` | `artifacts/unlabeled50.npz`, `artifacts/rbf_cap10k.npz`, and `splits.npz` if missing |
| 3 | `python scripts/save_inits.py` and `sh -c "cd artifacts/inits && sha256sum -c SHA256SUMS"` | `artifacts/inits/init_{size}_{seed}.pt` and `SHA256SUMS` |
| 4 | `python scripts/compare_teacher_norm.py` | `features/teacher_{imagenet,half}/` (train, val) and diagnostic table. **Decision P1** |
| 5 | `python scripts/benchmark.py --what inference --encoders random_small random_large teacher --batch 256` | `results/benchmark/inference_<stamp>.json` |
| 6 | `python scripts/extract.py --kind random --size <size> --seed <seed> --splits train val test` and `python scripts/probe.py run --encoder-id random_<size>_s<seed> --split val` | A features and `results/probes/random_*_val_prelim.csv` |
| 7 | `python scripts/benchmark.py --what train --size small --steps 20`, repeated with `--size large` and with `--size small --unlabeled-frac 0.5` | `results/benchmark/train_<size>_u<frac>_<stamp>.json`. **Decision P2** |
| 8 | `python scripts/train.py --method vicreg --size small --seed 0 --epochs 20 --tag pilot` and the equivalent with `--method distill`, followed by `--lr 5e-4`, `2e-3`, and `4e-3` with `--tag grid` | Pilots and learning rate grid in `results/runs/`. **Decision P3** |
| 9 | `bash scripts/run_all.sh --stage u50 --lr 2e-3 --epochs 50` and `bash scripts/run_all.sh --stage u100 --lr 2e-3 --epochs 50` | 20 runs (B and C × 5 seeds across student sizes × 2 conditions, with 3 small-student seeds and 2 large-student seeds) |
| 9a | `python scripts/resume.py results/runs/<run_id>` | Resumes an interrupted run from `last.pt` |
| 10 | `python scripts/make_campaign.py` | `artifacts/campaign.csv` (26 encoders) |
| 11 | `bash scripts/run_all.sh --stage extract` | Train/val/test features for 26 encoders in `features/` |
| 12 | `python scripts/probe.py select --campaign artifacts/campaign.csv` | `artifacts/svm_params.json` |
| 13 | `bash scripts/run_all.sh --stage probes` and `bash scripts/run_all.sh --stage diagnose` | `results/probes/<encoder_id>_test.csv` and `_test_diagnostics.csv` |
| 14 | `python scripts/aggregate.py --campaign artifacts/campaign.csv --split test` | `results/tables/<stamp>/` |
| 15 | `python scripts/plot.py --tables results/tables/<stamp> --campaign artifacts/campaign.csv` | `results/figures/<stamp>/` (6 PNGs and `tsne_coords.npz`) |
| 16 | `python scripts/export_tables.py --tables results/tables/<stamp> --benchmark results/benchmark/inference_<stamp>.json --campaign artifacts/campaign.csv`, using the JSON from step 5 | `results/latex/<stamp>/` (11 `.tex` files and `numbers.txt`) |

Each of these decisions is a prerequisite for the next step. See
[Current status](#current-status) for the outcomes.

- **P1** after step 4 selects the teacher normalization.
- **P2** after step 7 sets the compute budget and how the teacher runs.
- **P3** after step 8 sets the campaign learning rate and epoch count.

`run_all.sh` accepts `--dry-run` to print commands. The `extract`, `probes`,
and `diagnose` stages accept `--campaign <csv>`, and `probes` also accepts
`--svm-params <json>` (default `artifacts/svm_params.json`). The script runs one
command at a time under a lock in `results/run_all.lock` and writes a log to
`results/run_all_<stamp>.log`. Both paths use `MO433_RESULTS_DIR` when set.

If `train.py` finds an unfinished run with the same configuration, it exits
with code 1 and prints the `resume.py` command.

Step 2 exits with code 3 because Git already tracks the indices. To restore
the missing `.pt` files from step 3 after cloning, run `save_inits.py`
without arguments. It generates them in a temporary directory, verifies the
tracked `SHA256SUMS`, and copies them on success (code 0). A hash mismatch
causes the script to exit with code 1 before copying.

`export_tables.py` reads the CSVs from `aggregate.py`, the required step 5
inference benchmark JSON (`--benchmark`), the manifest, and the training runs
under `--runs` (default `results/runs/`). It gets the learning rate grid and
training costs from those runs. It requires the `pilot` and `grid` runs from
step 8 and exits with an error if they are missing. Its only external constant
is the 1,200 GPU-hour I-JEPA pretraining cost reported in the paper.

## Reproduce from a clean clone

A clone includes the two final report outputs under `results/`. Reproduction
writes directly to the local `results/` and `features/` directories and uses
the default paths under `artifacts/`. `make_campaign.py` writes
`artifacts/campaign.csv`, and `probe.py select` writes
`artifacts/svm_params.json`. `run_all.sh`, `aggregate.py`, `plot.py`,
and `export_tables.py` use these paths by default. On the campaign's RTX 5060
Ti, `u50` took about 7 hours and `u100` about 14 hours. Extraction, probes,
and diagnostics together took less than an hour.

```bash
# Container setup, see "Start from the terminal" for UID or GID values other than 1000.
docker compose up -d --build

# Cache the teacher at the pinned revision in the model-cache volume.
docker compose exec app python scripts/fetch_teacher.py

# Download EuroSAT into data/ via torchvision. Other scripts also download it on demand.
docker compose exec app python -c "from torchvision.datasets import EuroSAT; ds = EuroSAT(root='data', download=True); print(len(ds))"

# Recreate the .pt files and verify SHA256SUMS before copying them into place.
docker compose exec app python scripts/save_inits.py
docker compose exec app sh -c "cd artifacts/inits && sha256sum -c SHA256SUMS"

# Shortcut for the commands below (Bash or Zsh).
app() { docker compose exec app "$@"; }

# Steps 5 and 8 supply the inference benchmark, pilots, and learning rate grid for LaTeX.
app python scripts/benchmark.py --what inference --encoders random_small random_large teacher --batch 256
for m in vicreg distill; do app python scripts/train.py --method $m --size small --seed 0 --epochs 20 --tag pilot; done
for lr in 5e-4 2e-3 4e-3; do for m in vicreg distill; do app python scripts/train.py --method $m --size small --seed 0 --epochs 20 --lr $lr --tag grid; done; done

# Train 20 runs at 2e-3. The train.py default is 1e-3.
app bash scripts/run_all.sh --stage u50 --lr 2e-3 --epochs 50
app bash scripts/run_all.sh --stage u100 --lr 2e-3 --epochs 50

# Write the manifest to artifacts/campaign.csv.
app python scripts/make_campaign.py

# Extract features, select C/gamma in artifacts/svm_params.json, and run probes and diagnostics.
app bash scripts/run_all.sh --stage extract
app python scripts/probe.py select --campaign artifacts/campaign.csv
app bash scripts/run_all.sh --stage probes
app bash scripts/run_all.sh --stage diagnose

# Use the tables timestamp printed by aggregate.py and the benchmark timestamp from step 5.
app python scripts/aggregate.py --campaign artifacts/campaign.csv --split test
app python scripts/plot.py --tables results/tables/<tables_stamp> --campaign artifacts/campaign.csv
app python scripts/export_tables.py --tables results/tables/<tables_stamp> --benchmark results/benchmark/inference_<benchmark_stamp>.json --campaign artifacts/campaign.csv
```

- The LaTeX tables require steps 5 and 8, with about 4.4 GPU-hours for pilots
  and the grid search. `export_tables.py` requires `--benchmark` and the
  complete learning rate grid in `results/runs/`. Reproducing only the CSVs
  and figures can skip these steps.
- Add `--dry-run` to any `run_all.sh` command to list the planned commands
  (10 per training stage and 26 per evaluation stage). From a clean clone,
  dry runs of `extract`, `probes`, and `diagnose` require
  `artifacts/campaign.csv` from `make_campaign.py` or a manifest passed
  with `--campaign`. For long sessions, add `-d` to `docker compose exec`
  in the shortcut function to free the terminal. The log is available in
  `results/run_all_<stamp>.log`.
- `run_all.sh` runs campaign training without tags. The manifest excludes
  tagged runs and step 8 uses the `pilot` and `grid` tags.
- If training is interrupted, rerun the same command. `train.py` prints the
  `resume.py` command for the unfinished run.
- `artifacts/svm_params.json` should contain `linear_C` 0.1, `rbf_C` 10,
  and `rbf_gamma` `scale`. The reference `encoder_id` includes the new
  run's timestamp.
- Without `--tsne-coords`, `plot.py` recalculates t-SNE from the step 11
  features and writes `tsne_coords.npz` alongside the six PNGs. Use the same
  manifest that produced the tables. The script requires tables from the
  test split with matching encoders.
- Compare `main.csv` and `gap.csv` using the [reproduction criterion](#reproduction-criterion).
  `per_run.csv` and `diagnostics_test.csv` contain timestamped
  `encoder_id` and `created_at` values that change with each run.

Steps 4 and 7 are optional for reproducing results. They repeat the
pre-campaign decisions.

- `compare_teacher_norm.py` (P1)
- `benchmark.py --what train ...` (P2)

## Reproduction criterion

- **Reference environment.** NVIDIA GeForce RTX 5060 Ti 16 GB, driver
  617.42, CUDA 13.0, and PyTorch 2.14.1+cu130, using the image built from
  this `Dockerfile` and `uv.lock`. Each `run.json` records `torch` and
  `device`. Training reproduced bit for bit on this setup. A rerun matched
  the campaign's `metrics.csv` in every column apart from timing.
  `main.csv` and `gap.csv` must reproduce the means and standard deviations
  across seeds to the decimal precision published in the report.
- **Other hardware or drivers.** Different CUDA kernels can change the
  training results. The criterion specified here, pending a reproduction
  run outside the reference environment, is that each `mean` in `main.csv`
  be within two standard deviations across seeds (`std` in the report) or
  0.5 percentage points, whichever is greater. Each `gap_mean` in
  `gap.csv` must stay positive in all 48 cells, as in the report (+1.08 to
  +5.98 percentage points).

## Tests

```bash
docker compose exec app pytest -q -m "not slow"
docker compose exec app pytest -q -m gpu
```

The `gpu` marker requires CUDA, `data` requires EuroSAT in `data/`, and
`slow` marks tests that take several minutes or longer. The quick suite
excludes the 10 `slow` tests. If CUDA is unavailable, use
`pytest -q -m "not slow and not gpu"`. On a clone, pytest skips one test
in `tests/test_export_tables.py`. That test checks the cost tables against
campaign inputs using the training runs and the benchmark from the local
`results/` directory. Run `save_inits.py` first to restore the
initialization files used by the tests.

## Check data and indices

Read the tracked indices without downloading data or writing files.

```bash
docker compose exec app python -c "from dataset.splits import load_splits; s, subsets = load_splits(); print({k: len(v) for k, v in s.items()}); print({k: len(v) for k, v in subsets.items()})"
```

Download EuroSAT into `data/`. The scripts also download it on demand.

```bash
docker compose exec app python -c "from torchvision.datasets import EuroSAT; ds = EuroSAT(root='data', download=True); print(len(ds))"
```

Read a test batch with the evaluation transform. The loaders require
`num_workers` to be greater than zero.

```bash
docker compose exec app python -c "from dataset.loaders import supervised_loader; x, y = next(iter(supervised_loader('test', num_workers=2))); print(x.shape, y.shape)"
```

## Dependencies and persistence

The image uses Python 3.12 and `uv sync --locked --no-dev --no-install-project`
to install the versions in `uv.lock` and check them against `pyproject.toml`.
It uses the project's CUDA 13.0 index. The wheels supply the required CUDA
libraries, and the code runs without compiling CUDA extensions or requiring a
CUDA `devel` image.

The `/opt/venv` environment lives outside the source mount, following
[uv's Docker integration guidance](https://docs.astral.sh/uv/guides/integration/docker/).
Edits to `.py` files take effect through the mount. After changing
dependencies, update the lockfile inside the container and rebuild.

```bash
docker compose exec app uv lock
docker compose up -d --build
```

- The entire repository root is mounted at `/workspace`. Source code,
  `data/`, `artifacts/`, `results/`, and `features/` persist on the host.
- The `model-cache` volume preserves the Hugging Face, PyTorch, and uv
  caches in `/home/vscode/.cache` across container recreations.
- The first build downloads dependencies, including several GB of
  PyTorch/CUDA libraries. The scripts download the dataset and checkpoint
  when they first need them.
- Shared memory defaults to 2 GB. Set it with `SHM_SIZE`, as in
  `SHM_SIZE=4gb docker compose up -d`.

To stop the container, run the following command.

```bash
docker compose down
```

This command keeps the cache volume. To remove the cache volume while keeping
files in the project directory, use `docker compose down -v`.
