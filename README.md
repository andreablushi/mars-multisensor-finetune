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
uv run python scripts/benchmark.py run_name=<group>/<name>                            # here
uv run python scripts/benchmark.py dh=true run_name=<group>/<name>                    # on DigitalHub
uv run python scripts/benchmark.py dh=true mae_ref=<tag> run_name=<group>/<name>      # a model of an MAE branch
uv run python scripts/benchmark_swim.py dh=true evaluate=true run_name=<group>/<name> # the logged heads alone
uv run python scripts/benchmark_swim.py dh=true swim.protocols=[fine-tune] run_name=<group>/<name>  # fine-tuning alone
uv run python scripts/benchmark_mars_bench.py dh=true resolution=coarser run_name=<group>/<name>    # Mars-Bench at 48 m alone
```

- The model is rebuilt from what its W&B training run logged: overrides change `swim.*`,
  `lavaflow.*`, `mars_bench.*` and `digitalhub.*`, and `++` a logged key (`++dataset.budget.CTX=96`).
- `finetune=true` fine-tunes alone, `evaluate=true` scores the last logged heads alone.
- DigitalHub needs `dhcli register <endpoint>` and `dhcli login` once, and the MAE's project secrets.

## Requirements

Jobs install `requirements.txt`. Export it again whenever `uv.lock` changes:

```bash
uv export --no-hashes --no-dev --group digitalhub --no-emit-project --no-sources -o requirements.txt
uv lock
```
