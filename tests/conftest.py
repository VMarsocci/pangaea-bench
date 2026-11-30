"""Shared fixtures for the PANGAEA test suite.

Markers (registered below):
    gpu      - needs a CUDA device (end-to-end CLI runs use NCCL like run.py does)
    slow     - takes more than a few seconds per case
    weights  - downloads pretrained checkpoints (opt-in: `-m weights`)
"""

import os
import socket
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
from hydra import compose, initialize_config_dir
from omegaconf import DictConfig, OmegaConf

REPO = Path(__file__).resolve().parents[1]
CONFIG_DIR = str(REPO / "configs")
ALL_ENCODERS = sorted(p.stem for p in (REPO / "configs" / "encoder").glob("*.yaml"))


def pytest_configure(config):
    for name, doc in [
        ("gpu", "needs a CUDA device"),
        ("slow", "slow test"),
        ("weights", "downloads pretrained weights (opt-in)"),
        ("network", "fetches model code from the internet (torch.hub)"),
    ]:
        config.addinivalue_line("markers", f"{name}: {doc}")


def pytest_collection_modifyitems(config, items):
    markexpr = config.getoption("-m") or ""
    skip_gpu = pytest.mark.skip(reason="no CUDA device")
    skip_w = pytest.mark.skip(reason="weights tests are opt-in: run with -m weights")
    for item in items:
        if "gpu" in item.keywords and not torch.cuda.is_available():
            item.add_marker(skip_gpu)
        if "weights" in item.keywords and "weights" not in markexpr:
            item.add_marker(skip_w)


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture(scope="session")
def dist_env():
    """Single-process gloo group: evaluators read RANK and call all_reduce."""
    os.environ.setdefault("RANK", "0")
    os.environ.setdefault("LOCAL_RANK", "0")
    os.environ.setdefault("WORLD_SIZE", "1")
    if not dist.is_initialized():
        os.environ["MASTER_ADDR"] = "127.0.0.1"
        os.environ["MASTER_PORT"] = str(_free_port())
        dist.init_process_group("gloo", rank=0, world_size=1)
    yield


@pytest.fixture(scope="session")
def device() -> torch.device:
    # PANGAEA_TEST_DEVICE=cpu isolates failures: one CUDA device-side assert
    # poisons the context for every following test in the session.
    forced = os.environ.get("PANGAEA_TEST_DEVICE")
    if forced:
        return torch.device(forced)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def compose_cfg(overrides: list[str], config_name: str = "train") -> DictConfig:
    with initialize_config_dir(version_base=None, config_dir=CONFIG_DIR):
        return compose(config_name=config_name, overrides=overrides)


def no_download(cfg: DictConfig) -> DictConfig:
    """Build encoders with random weights: never hit the network in unit tests."""
    OmegaConf.set_struct(cfg, False)
    if "download_url" in cfg.encoder:
        cfg.encoder.download_url = None
    return cfg
