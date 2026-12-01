# 🛠️ Setup

Installation, data access and logging for PANGAEA. Back to the [README](README.md).

## Installation

Clone the repository:
```
git clone https://github.com/VMarsocci/pangaea-bench.git
cd pangaea-bench
```

**Dependencies**

The project uses [uv](https://docs.astral.sh/uv/) for environment and dependency management. [Install uv](https://docs.astral.sh/uv/getting-started/installation/#installation-methods), then:

```bash
uv sync --all-groups
uv run pre-commit install --install-hooks
```

`uv sync`:

1. Installs a matching Python interpreter (3.11, 3.12, or 3.13) if missing.
2. Creates `.venv/` in the project root.
3. Installs all locked runtime + dev dependencies.
4. Installs `pangaea` itself in editable mode.

PyTorch is installed from PyPI's default `torch` wheel, which bundles CUDA at build time and falls back to CPU automatically when no NVIDIA driver is present; the lockfile works on a laptop and on a GPU box.

Run things through uv:

```bash
uv run pytest
uv run pre-commit run --all-files
uv run torchrun --nnodes=1 --nproc_per_node=1 pangaea/run.py ...
```

See [tests/README.md](tests/README.md) for the test suite (fast unit tests, end-to-end CLI runs and opt-in GPU/weights tests).

Adding or removing a dependency:

```bash
uv add <pkg>             # runtime
uv add --group dev <pkg> # dev-only
uv remove <pkg>
```

## 📡 Offline Weights & Biases (wandb) Syncing

This repository supports offline wandb logging, which is useful when running experiments on compute clusters without internet access. The `wandb-osh` (Offline Sync Hook) module enables automatic syncing of wandb logs from offline compute nodes to wandb via a head node with internet access.

### How it Works

1. **Compute nodes** (without internet): Set `wandb_offline=true` during training. The hook automatically creates sync request files in a shared communication directory (`~/.wandb_osh_communication` by default).
2. **Head node** (with internet): Run the `wandb-osh` command, which monitors the communication directory and synchronizes runs to wandb whenever a sync request is detected.

### Usage

To enable offline mode during training on compute nodes, add the `wandb_offline=true` flag:

```bash
torchrun --nnodes=1 --nproc_per_node=1 pangaea/run.py \
   --config-name=train \
   dataset=hlsburnscars \
   encoder=remoteclip \
   decoder=seg_upernet \
   preprocessing=seg_default \
   criterion=cross_entropy \
   task=segmentation \
   wandb_offline=true
```

You can also customize the communication directory where sync requests are written. By default, it uses `~/.wandb_osh_communication`. To use a different directory (useful for shared file systems on clusters), specify it via the `wandb_offline_sync_communication_dir` parameter:

```bash
torchrun --nnodes=1 --nproc_per_node=1 pangaea/run.py \
   --config-name=train \
   dataset=hlsburnscars \
   encoder=remoteclip \
   decoder=seg_upernet \
   preprocessing=seg_default \
   criterion=cross_entropy \
   task=segmentation \
   wandb_offline=true \
   wandb_offline_sync_communication_dir=/shared/filesystem/.wandb-osh
```

On your **head node with internet access**, start the sync daemon, pointing it to the same communication directory:

```bash
wandb-osh --communication-dir /shared/filesystem/.wandb-osh
```

This will monitor the specified communication directory and automatically sync runs. For additional options and advanced usage, see `wandb-osh --help` or the [wandb-osh documentation](https://github.com/klieret/wandb-offline-sync-hook).


## 📦 Data

Dataset configs set `auto_download: True`: the data is downloaded to `dataset.root_path` (`./data/<name>` by default) the first time it is used. Most datasets are hosted on Hugging Face. To use an existing local copy, override `dataset.root_path=/path/to/data`.

**DynamicEarthNet** and **Five Billion Pixels** (in the versions used in PANGAEA) are downloaded from [EOTDL](https://www.eotdl.com), which requires a free account. To set it up:
1. Sign up at EOTDL and copy the API key from your profile.
2. Run `export EOTDL_API_KEY=<your key>`, or run `uvx eotdl auth login` once.

Interrupted downloads resume where they stopped.

The Geo-Bench datasets also need `export GEO_BENCH_DIR=/path/to/geobench`. **BioMassters** and the cross-sensor version of Five Billion Pixels must still be downloaded manually (see the [Dataset Guide](DATASET_GUIDE.md#biomassters)).

See the [Dataset Guide](DATASET_GUIDE.md) for the processing requirements of each dataset.
