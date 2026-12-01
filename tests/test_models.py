"""Encoder -> preprocessing -> decoder contract, for every encoder and every README pipeline.

Uses random weights (no downloads) and synthetic samples built from the real dataset
configs, pushed through the real preprocessors and collate functions, i.e. exactly the
tensors run.py would feed the model.
"""

import gc
import logging

import pytest
import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf

from pangaea.engine.evaluator import Evaluator
from pangaea.utils.collate_fn import get_collate_fn, get_det_collate_fn
from tests.conftest import ALL_ENCODERS, compose_cfg, no_download
from tests.synthetic import fake_sample, kind_from_cfg
from tests.test_configs import READMES

SEG_BASE = [
    "task=segmentation",
    "dataset=sen1floods11",
    "decoder=seg_upernet",
    "preprocessing=seg_default",
    "criterion=cross_entropy",
]


# Encoders that need a non-default pairing (documented in README / configs).
PAIRING = {
    "unet_encoder": ["decoder=seg_unet", "finetune=True"],
    "vit_scratch": ["finetune=True"],
    # vit_mi requires (B C T H W) input -> multi-temporal dataset (pre-existing constraint)
    "vit_mi": ["dataset=pastis", "decoder=seg_upernet_mt_ltae", "preprocessing=seg_resize"],
    # RAMEN: output_res sets the token grid (512 px * 10 m / 160 m = 32x32); the
    # default 40 m (128x128 tokens on a 512 px tile) does not fit a 12 GB GPU
    "ramen": ["encoder.output_res=160.0"],
}
# Encoders whose constructor itself needs the checkpoint / network.
BUILD_NEEDS_WEIGHTS = {
    "galileo": "builds its architecture from a downloaded config.json",
    "terramind_base": "loads the checkpoint inside the constructor",
    "terramind_base_optical": "loads the checkpoint inside the constructor",
    "terramind_large": "loads the checkpoint inside the constructor",
    "terramind_tiny": "loads the checkpoint inside the constructor",
    "terramind_optical_tiny": "loads the checkpoint inside the constructor",
}
SKIP = {"unet_encoder_mi": "README: 'There is no multi-temporal UNet supported.'"}
# fetch their (pinned) model code from GitHub via torch.hub at build time
NEEDS_NETWORK = {"anysat", "mmearth", "mmearth_optical"}
# per-encoder sliding-window batch for the full-tile eval test (fits a 12 GB GPU)
SLIDE_BATCH = {"anysat": 2, "ramen": 1}  # anysat: ~2 GiB per 224 px tile at patch_size 80 m
MEMORY_HEAVY: dict[str, str] = {}


def encoder_overrides(name: str) -> list[str]:
    extra = PAIRING.get(name, [])
    keys = {e.split("=")[0] for e in extra}
    return [b for b in SEG_BASE if b.split("=")[0] not in keys] + extra + [f"encoder={name}"]


def encoder_params():
    out = []
    for name in ALL_ENCODERS:
        marks = []
        if name in SKIP:
            marks.append(pytest.mark.skip(reason=SKIP[name]))
        if name in BUILD_NEEDS_WEIGHTS:
            marks.append(pytest.mark.weights)
        if name in NEEDS_NETWORK:
            marks.append(pytest.mark.network)
        if name in MEMORY_HEAVY:
            marks.append(pytest.mark.xfail(reason=MEMORY_HEAVY[name], strict=False,
                                           raises=torch.OutOfMemoryError))
        out.append(pytest.param(name, marks=marks, id=name))
    return out


def maybe_no_download(cfg, name):
    return cfg if name in BUILD_NEEDS_WEIGHTS else no_download(cfg)


@pytest.fixture(autouse=True)
def _cleanup(monkeypatch, tmp_path):
    monkeypatch.setenv("GEO_BENCH_DIR", str(tmp_path))
    yield
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def build(cfg, device):
    encoder = instantiate(cfg.encoder)
    decoder = instantiate(cfg.decoder, encoder=encoder).to(device)
    return encoder, decoder


def batch_from(cfg, split: str, n: int, kind: str, encoder):
    # change detection datasets (xView2, SpaceNet7-CD) stack pre/post as T=2
    frames = 2 if "change_detection" in str(cfg.task.trainer.get("_target_", "")) or (
        "siam" in cfg.decoder._target_.lower()) else None
    pre = instantiate(
        cfg.preprocessing[split],
        dataset_cfg=cfg.dataset,
        encoder_cfg=cfg.encoder,
        _recursive_=False,
    )
    g = torch.Generator().manual_seed(0)
    samples = [pre(fake_sample(cfg.dataset, kind, g, frames)) for _ in range(n)]
    mods = list(encoder.input_bands.keys())
    collate = get_det_collate_fn(mods) if kind == "det" else get_collate_fn(mods)
    return collate(samples)


@pytest.mark.slow
@pytest.mark.parametrize("encoder_name", encoder_params())
def test_encoder_features_and_seg_train_step(encoder_name, device):
    cfg = maybe_no_download(compose_cfg(encoder_overrides(encoder_name)), encoder_name)
    encoder, decoder = build(cfg, device)
    batch = batch_from(cfg, "train", 2, "seg", encoder)
    img = {k: v.to(device) for k, v in batch["image"].items()}
    target = batch["target"].to(device)
    S = encoder.input_size
    if not any("seg_resize" in o for o in encoder_overrides(encoder_name)):
        assert target.shape[-2:] == (S, S), "train preprocessing must crop to encoder size"

    # encoder contract: one feature map per declared output_dim, channel count matches
    with torch.no_grad():
        enc_in = img if encoder.multi_temporal else {k: v[:, :, 0] for k, v in img.items()}
        feats = encoder(enc_in)
    if encoder_name == "unet_encoder":
        # UNet returns deepest-first plus the bottleneck; its own decoder handles that
        assert set(encoder.output_dim) <= {f.shape[1] for f in feats}
    else:
        assert len(feats) == len(encoder.output_dim), "len(features) != len(output_dim)"
        for f, d in zip(feats, encoder.output_dim):
            assert f.shape[0] == 2 and f.shape[1] == d, (tuple(f.shape), d)
    assert all(torch.isfinite(f).all() for f in feats)

    # decoder train step: frozen encoder, decoder gets gradients
    decoder.train()
    logits = decoder(img, output_shape=target.shape[-2:])
    assert logits.shape == (2, cfg.dataset.num_classes, *target.shape[-2:])
    loss = instantiate(cfg.criterion)(logits, target)
    assert torch.isfinite(loss)
    loss.backward()
    if not cfg.finetune:
        enc_grads = [p.grad for p in decoder.encoder.parameters() if p.grad is not None]
        assert not enc_grads, "encoder should be frozen when finetune=false"
    dec_params = [p for n, p in decoder.named_parameters() if not n.startswith("encoder.")]
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in dec_params)


@pytest.mark.slow
@pytest.mark.parametrize("encoder_name", encoder_params())
def test_seg_sliding_eval_full_tile(encoder_name, device):
    """Eval path: test preprocessing (no crop) + sliding inference on the full tile."""
    if encoder_name in PAIRING and "dataset=pastis" in PAIRING[encoder_name]:
        pytest.skip("resize pipeline, no sliding window")
    cfg = maybe_no_download(compose_cfg(encoder_overrides(encoder_name)), encoder_name)
    encoder, decoder = build(cfg, device)
    decoder.eval()
    batch = batch_from(cfg, "test", 1, "seg", encoder)
    img = {k: v.to(device) for k, v in batch["image"].items()}
    H = cfg.dataset.img_size
    with torch.no_grad():
        logits = Evaluator.sliding_inference(
            decoder, img, encoder.input_size, output_shape=(H, H),
            max_batch=SLIDE_BATCH.get(encoder_name, 8),
        )
    assert logits.shape == (1, cfg.dataset.num_classes, H, H)
    assert torch.isfinite(logits).all()


# --------------------------------------------------------------------------- README


# README examples that fail identically on main (checked against main's code).
README_PRE_EXISTING: dict[str, str] = {}


def _readme_train_cases():
    cases = []
    for line, config_name, overrides in READMES:
        if config_name != "train":
            continue
        try:
            compose_cfg(overrides)
        except Exception:
            continue  # broken examples are reported by test_configs
        tag = "-".join(o.split("=")[1] for o in overrides[:3])
        marks = []
        for key, why in README_PRE_EXISTING.items():
            if key in tag and (key != "biomassters-prithvi-reg_upernet" or tag == key):
                marks.append(pytest.mark.xfail(reason=why, strict=True))
        if any("terramind" in o for o in overrides):
            marks.append(pytest.mark.weights)
        cases.append(pytest.param(overrides, id=f"L{line}-{tag}", marks=marks))
    return cases


@pytest.mark.slow
@pytest.mark.parametrize("overrides", _readme_train_cases())
def test_readme_pipeline_forward_and_loss(overrides, device, monkeypatch, tmp_path):
    monkeypatch.setenv("GEO_BENCH_DIR", str(tmp_path))
    cfg = compose_cfg(overrides)
    if not any("terramind" in o for o in overrides):
        cfg = no_download(cfg)
    kind = kind_from_cfg(cfg)
    if "KNN" in cfg.task.trainer._target_:
        pytest.skip("k-NN probe has no forward/loss; covered by test_cli")
    encoder, decoder = build(cfg, device)
    batch = batch_from(cfg, "train", 2, kind, encoder)
    img = {k: v.to(device) for k, v in batch["image"].items()}
    decoder.train()

    if kind == "det":
        targets = [
            {"boxes": b.to(device), "labels": l.to(device)}
            for b, l in zip(batch["boxes"], batch["labels"])
        ]
        losses = decoder(img, targets)
        loss = sum(losses.values())
        assert torch.isfinite(loss)
        loss.backward()
        decoder.eval()
        with torch.no_grad():
            out = decoder(img)
        assert len(out) == 2 and {"boxes", "scores", "labels"} <= set(out[0])
        return

    target = batch["target"].to(device)
    out_shape = target.shape[-2:] if kind in ("seg", "reg") else None
    logits = decoder(img, output_shape=out_shape) if out_shape else decoder(img)
    crit = instantiate(cfg.criterion)
    if kind == "reg":
        loss = crit(logits.squeeze(1), target)
        assert logits.shape[-2:] == target.shape[-2:]
    elif kind == "cls_ml":
        assert logits.shape == (2, cfg.dataset.num_classes)
        loss = crit(logits, target)
    elif kind == "cls":
        assert logits.shape == (2, cfg.dataset.num_classes)
        loss = crit(logits, target)
    else:
        n_out = cfg.dataset.num_classes
        assert logits.shape == (2, n_out, *target.shape[-2:])
        loss = crit(logits, target if n_out > 1 else target.float().unsqueeze(1))
    assert torch.isfinite(loss)
    loss.backward()


# --------------------------------------------------------------------- weights


@pytest.mark.weights
@pytest.mark.parametrize("encoder_name", ALL_ENCODERS)
def test_pretrained_weights_load_cleanly(encoder_name, caplog):
    """Downloads the real checkpoint and checks nothing important was left random."""
    if "scratch" in encoder_name or "unet_encoder" in encoder_name:
        pytest.skip("trained from scratch")
    cfg = compose_cfg(encoder_overrides(encoder_name))
    OmegaConf.resolve(cfg)
    encoder = instantiate(cfg.encoder)
    logger = logging.getLogger("weights-test")
    with caplog.at_level(logging.WARNING, logger="weights-test"):
        encoder.load_encoder_weights(logger)
    assert "Missing parameters" not in caplog.text, caplog.text[:2000]
    assert "Incompatible parameters" not in caplog.text, caplog.text[:2000]
