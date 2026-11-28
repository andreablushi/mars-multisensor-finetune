# SWIM Ice Benchmark of the Multi-Sensor Masked Autoencoder

The SWIM ice benchmark of a model trained by
[mars-multisensor-mae](https://github.com/andreablushi/mars-multisensor-mae), on the labels of
[mars-multisensor-benchmark](https://github.com/andreablushi/mars-multisensor-benchmark).

## Setup

```bash
git clone https://github.com/andreablushi/mars-multisensor-mae ../mars-multisensor-mae
git clone https://github.com/andreablushi/mars-multisensor-benchmark ../mars-multisensor-benchmark
git clone https://github.com/andreablushi/mars-multisensor-dataset ../mars-multisensor-dataset
uv sync --group digitalhub
cp .env.example .env                           # then fill it in
git config core.hooksPath .githooks            # ruff runs before a push
```

## Run here or on DigitalHub

```bash
uv run python scripts/benchmark.py <group>/<name>                                   # here
uv run python scripts/benchmark.py --dh --ref main <group>/<name>                   # on DigitalHub
uv run python scripts/benchmark.py --dh --mae-ref <tag> <group>/<name>              # a model of an MAE branch
uv run python scripts/benchmark.py --dh --ref main --evaluate <group>/<name>        # the logged heads alone
```

- The model is rebuilt from what its W&B training run logged, so overrides change only
  `benchmark.*` and `digitalhub.*`.
- `--finetune` fine-tunes alone, `--evaluate` scores the last logged heads alone.
- DigitalHub needs `dhcli register <endpoint>` and `dhcli login` once, and the MAE's project secrets.

## Run on Leonardo

Once, on a login node, beside the four clones and a `.env` holding `SBATCH_ACCOUNT` and the W&B keys:

```bash
export UV_PYTHON=3.13 UV_CACHE_DIR=$WORK/uv/cache UV_PYTHON_INSTALL_DIR=$WORK/uv/python
export VIRTUAL_ENV=$WORK/envs/mars-multisensor-finetune
rm -rf "$VIRTUAL_ENV" && uv venv "$VIRTUAL_ENV"
uv pip install -r requirements.txt
uv pip install --no-deps -e . -e ../mars-multisensor-mae -e ../mars-multisensor-dataset -e ../mars-multisensor-benchmark
```

Rebuild it after a pull that changes `requirements.txt`. The builds and their cut tiles are the
MAE's (its README). Then submit from the repo:

```bash
scripts/leonardo/slurm/submit.sh benchmark <group>/<name> [--finetune] [key=value ...]
squeue --me                                    # the GPU job, then its W&B sync
```

- The login node downloads the model and its logged config; the job runs offline and the sync job
  uploads its run to W&B once it succeeds.
- `--evaluate` alone runs on DigitalHub only. SLURM logs are in `$WORK/logs`.

## Requirements

Jobs install `requirements.txt`. Export it again whenever `uv.lock` changes:

```bash
uv export --no-hashes --no-dev --group digitalhub --no-emit-project --no-sources -o requirements.txt
uv lock
```
