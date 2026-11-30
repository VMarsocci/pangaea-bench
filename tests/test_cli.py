"""End-to-end: the real `torchrun pangaea/run.py` on synthetic datasets (no downloads).

Each run trains for 2 tiny epochs on 8 synthetic samples, then evaluates on test.
Needs one CUDA GPU (run.py hardcodes NCCL + cuda). About 30-60 s per run.
If NCCL cannot initialise on your machine, run with PANGAEA_TEST_DIST_BACKEND=gloo.

The synthetic dataset is copied into a temp dir as a standalone module so the same
runs also work against main's code (see test_main_checkpoint_still_tests_on_pr).
"""

import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import torch
import yaml

from tests.conftest import REPO

pytestmark = [pytest.mark.gpu, pytest.mark.slow]

MAIN_WT = os.environ.get("PANGAEA_MAIN_WORKTREE")  # optional: path to a main checkout
SHIM = REPO / "tests" / "run_with_backend.py"


def _free_port() -> int:
    import socket

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]

COMMON = [
    "num_workers=0", "test_num_workers=0", "batch_size=2", "test_batch_size=1",
    "task.trainer.n_epochs=2", "task.trainer.eval_interval=1",
    "task.trainer.ckpt_interval=1", "task.trainer.log_interval=1",
]

PIPELINES = {
    "seg": ["task=segmentation", "dataset=sen1floods11", "encoder=unet_encoder",
            "decoder=seg_unet", "preprocessing=seg_default", "criterion=cross_entropy",
            "finetune=True", "dataset.img_size=64", "+dataset.kind=seg"],
    "reg": ["task=regression", "dataset=biomassters", "encoder=unet_encoder",
            "decoder=reg_unet", "preprocessing=reg_default", "criterion=mse",
            "finetune=True", "dataset.img_size=64", "dataset.multi_temporal=1",
            "+dataset.kind=reg"],
    "cls": ["task=linear_classification", "dataset=mbrickkiln", "encoder=resnet50_scratch",
            "decoder=cls_linear", "preprocessing=cls_resize", "criterion=cross_entropy",
            "dataset.img_size=64", "+dataset.kind=cls"],
    "knn": ["task=knn_probe", "dataset=meurosat", "encoder=resnet50_scratch",
            "decoder=cls_knn", "preprocessing=cls_resize", "criterion=none",
            "dataset.img_size=64", "+dataset.kind=cls", "decoder.knn_k=4"],
    "det": ["task=object_detection", "dataset=nzcattle_det", "encoder=resnet50_scratch",
            "decoder=det_faster_rcnn", "preprocessing=det_default", "criterion=none",
            "dataset.img_size=128", "+dataset.kind=det"],
}


@pytest.fixture(scope="module")
def synth_dir(tmp_path_factory):
    d = tmp_path_factory.mktemp("synthpkg")
    src = (REPO / "tests" / "synthetic.py").read_text()
    (d / "pangaea_test_synth.py").write_text(src)
    return d


def run(args, cwd, synth_dir, tmp, timeout=900, extra_env=None):
    env = dict(os.environ)
    env["PYTHONPATH"] = f"{cwd}{os.pathsep}{synth_dir}"
    env["GEO_BENCH_DIR"] = str(tmp)
    env["WANDB_DIR"] = str(tmp)
    env["WANDB_MODE"] = env.get("WANDB_MODE", "offline")
    env.update(extra_env or {})
    # --master_port=0 hangs the c10d rendezvous; pick a free port instead.
    launch = [str(SHIM), "pangaea/run.py"] if env.get("PANGAEA_TEST_DIST_BACKEND") else ["pangaea/run.py"]
    cmd = [sys.executable, "-m", "torch.distributed.run", "--nnodes=1",
           "--nproc_per_node=1", f"--master_port={_free_port()}", *launch, *args,
           f"hydra.run.dir={tmp}/hydra"]
    p = subprocess.run(cmd, cwd=cwd, env=env, capture_output=True, text=True, timeout=timeout)
    if p.returncode != 0:
        raise AssertionError(f"run.py failed ({p.returncode}):\n{p.stdout[-3000:]}\n{p.stderr[-5000:]}")
    return p


def train(kind, tmp, synth_dir, cwd=REPO, extra=()):
    work = tmp / "work"
    common = [c for c in COMMON if kind != "knn" or not re.search(r"_interval=", c)]
    args = ["--config-name=train", *PIPELINES[kind],
            "dataset._target_=pangaea_test_synth.SyntheticDataset",
            *common, f"work_dir={work}", *extra]
    run(args, cwd, synth_dir, tmp)
    exps = [p for p in work.iterdir() if p.is_dir()]
    assert len(exps) == 1, exps
    return exps[0]


def log_text(exp, name):
    return (exp / f"{name}-0").read_text()  # init_logger appends "-<rank>"


# ---------------------------------------------------------------- train + test


@pytest.fixture(scope="module")
def seg_exp(tmp_path_factory, synth_dir):
    return train("seg", tmp_path_factory.mktemp("seg"), synth_dir)


def test_seg_train_writes_checkpoints_config_and_test_metrics(seg_exp):
    names = {p.name for p in seg_exp.iterdir()}
    assert any(n.endswith("_best.pth") for n in names), names
    assert any(n.endswith("_final.pth") for n in names), names
    assert (seg_exp / "configs" / "config.yaml").exists()
    log = log_text(seg_exp, "train.log")
    assert "[samples] split=train used=8 full=8" in log
    assert re.search(r"\[test\].*Mean", log), "no test metrics after training"


def test_seg_test_mode_reproduces_train_time_test_metrics(seg_exp, tmp_path, synth_dir):
    run(["--config-name=test", f"ckpt_dir={seg_exp}"], REPO, synth_dir, tmp_path)
    train_miou = re.findall(r"\[test\] ------- IoU.*?Mean\s+([\d.]+)", log_text(seg_exp, "train.log"), re.S)
    test_miou = re.findall(r"\[test\] ------- IoU.*?Mean\s+([\d.]+)", log_text(seg_exp, "test.log"), re.S)
    assert train_miou and test_miou
    assert train_miou[-1] == test_miou[-1], (train_miou, test_miou)


def test_seg_test_mode_saves_predictions_and_visualizations(seg_exp, tmp_path, synth_dir):
    out = tmp_path / "preds"
    run(["--config-name=test", f"ckpt_dir={seg_exp}", "save_predictions=true",
         "save_visualizations=true", "max_samples_to_visualize=3", f"save_output_dir={out}",
         "test_log_name=vis.log"], REPO, synth_dir, tmp_path)
    saved = sorted(p.name for p in (out / "predictions").glob("*.tif"))
    assert len(saved) == 3 and set(saved) <= {f"test_{i:03d}.tif" for i in range(4)}
    assert len(list((out / "visualizations").glob("*.png"))) == 3
    # NB: which 3 is arbitrary: the test loader uses DistributedSampler(shuffle=True)


def test_cross_test_on_other_dataset(seg_exp, tmp_path, synth_dir):
    before = {p.name: p.stat().st_mtime for p in seg_exp.glob("*.pth")}
    run(["--config-name=test", f"ckpt_dir={seg_exp}", "dataset=sen1floods11_africa",
         "dataset._target_=pangaea_test_synth.SyntheticDataset", "dataset.img_size=64",
         "+dataset.kind=seg", "test_log_name=africa.log"], REPO, synth_dir, tmp_path)
    log = log_text(seg_exp, "africa.log")
    assert re.search(r"\[test\].*Mean", log)
    after = {p.name: p.stat().st_mtime for p in seg_exp.glob("*.pth")}
    assert before == after, "cross-test must not touch checkpoints"
    saved = yaml.safe_load((seg_exp / "configs" / "config.yaml").read_text())
    assert saved["dataset"]["dataset_name"] == "Sen1Floods11", "training config was overwritten"


def test_limited_label_train_is_logged(tmp_path, synth_dir):
    exp = train("seg", tmp_path, synth_dir, extra=["limited_label_train=0.5",
                                                    "limited_label_strategy=random"])
    assert "[samples] split=train used=4 full=8" in log_text(exp, "train.log")


def test_final_ckpt_option(seg_exp, tmp_path, synth_dir):
    run(["--config-name=test", f"ckpt_dir={seg_exp}", "use_final_ckpt=true",
         "test_log_name=final.log"], REPO, synth_dir, tmp_path)
    assert "final" in log_text(seg_exp, "final.log")


# --------------------------------------------------------------- other tasks


@pytest.mark.parametrize("kind", ["reg", "cls", "knn", "det"])
def test_task_train_and_test(kind, tmp_path, synth_dir):
    exp = train(kind, tmp_path, synth_dir)
    assert re.search(r"\[test\]", log_text(exp, "train.log")), "no test metrics after training"
    if kind == "knn":
        # run.py calls evaluate(decoder, "test_model", ckpt) but KNNClassificationEvaluator's
        # 2nd positional arg is train_loader, and test-only mode never builds a train loader
        # -> TypeError. Identical on main.
        pytest.xfail("k-NN test-only mode passes 'test_model' as train_loader (same on main)")
    run(["--config-name=test", f"ckpt_dir={exp}"], REPO, synth_dir, tmp_path)
    assert (exp / "test.log-0").exists()


# -------------------------------------------------------------------- wandb


def test_wandb_offline_with_sync_hook(tmp_path, synth_dir):
    osh = tmp_path / "osh"
    train("seg", tmp_path, synth_dir, extra=[
        "use_wandb=true", "wandb_offline=true", f"wandb_offline_sync_communication_dir={osh}"])
    assert list(tmp_path.rglob("offline-run-*")), "no offline wandb run directory"
    assert osh.exists() and any(osh.iterdir()), "wandb_osh sync hook never triggered"


# ------------------------------------------------------------ backward compat


@pytest.mark.skipif(not MAIN_WT, reason="set PANGAEA_MAIN_WORKTREE=/path/to/main/checkout")
def test_main_checkpoint_still_tests_on_pr(tmp_path, synth_dir):
    """An experiment trained with main's code must still evaluate with the PR's code.
    Its saved config.yaml lacks every key the PR added."""
    exp = train("seg", tmp_path, synth_dir, cwd=Path(MAIN_WT))
    cfg = (exp / "configs" / "config.yaml").read_text()
    assert "wandb_offline" not in cfg, "expected a main-era config"
    run(["--config-name=test", f"ckpt_dir={exp}"], REPO, synth_dir, tmp_path)
    assert re.search(r"\[test\].*Mean", log_text(exp, "test.log"))
