# Benchmarks of the Multi-Sensor Masked Autoencoder

The SWIM ice, lava flow and Mars-Bench benchmarks of a model trained by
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
uv run python scripts/benchmark.py --run-name <group>/<name>                                # here
uv run python scripts/benchmark.py --dh --run-name <group>/<name>                           # on DigitalHub
uv run python scripts/benchmark.py --dh --mae-ref <tag> --run-name <group>/<name>           # a model of an MAE branch
uv run python scripts/benchmark_swim.py --dh --phase evaluate --run-name <group>/<name>     # the logged heads alone
uv run python scripts/benchmark_mars_bench_48m.py --dh --run-name <group>/<name>            # Mars-Bench at 48 m alone
uv run python scripts/benchmark_mars_bench_6m.py --dh --tasks mmls --protocols fine-tune --run-name <group>/<name>  # one task and protocol
```

- The switches are `--flags` (`--help` lists them; repeat `--tasks` or `--protocols` for several). The model is rebuilt from what its W&B training run logged: `key=value` overrides change `swim.*`,
  `lavaflow.*`, `mars_bench_6m.*`, `mars_bench_48m.*` and `digitalhub.*`, and `++` a logged key (`++dataset.budget.CTX=96`).
- `--phase finetune` trains the heads alone, `--phase evaluate` scores the last logged heads alone.
- A run of some tasks or protocols alone is tracked under its own name, never replacing a full run.
- DigitalHub needs `dhcli register <endpoint>` and `dhcli login` once, and the MAE's project secrets.

## Requirements

Jobs install `requirements.txt`. Export it again whenever `uv.lock` changes:

```bash
uv export --no-hashes --no-dev --group digitalhub --no-emit-project --no-sources -o requirements.txt
uv lock
```
