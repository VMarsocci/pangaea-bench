"""Regression tests for reported GitHub issues (#144, #157, #160, #166, #168, #171)."""

import copy

import numpy as np
import pytest
import torch
import yaml

from pangaea.engine.data_preprocessor import BandPadding
from pangaea.engine.evaluator import RegEvaluator, SegEvaluator
from tests.conftest import REPO
from tests.test_engine import Wrapped, band_meta, channel0_as_value, loader, onehot_from_channel0


# --------------------------------------------------------- #160 precision / recall
def test_seg_precision_and_recall_not_swapped(dist_env, tmp_path):
    """The example from issue #160: 7 predicted positives, 4 true positives, 4 targets."""
    target = torch.tensor([[0, 0, 0, 0], [0, 1, 1, 0], [0, 1, 1, 0], [0, 0, 0, 0]])
    pred = torch.tensor([[0, 0, 1, 0], [0, 1, 1, 0], [0, 1, 1, 1], [0, 0, 1, 0]])
    img = torch.zeros(1, 1, 4, 4)
    img[0, 0] = pred.float()
    samples = [{"image": {"optical": img}, "target": target, "metadata": {"filename": "x"}}]
    ev = SegEvaluator(loader(samples, ["bg", "fg"], batch_size=1), tmp_path,
                      torch.device("cpu"), inference_mode="whole")
    m, _ = ev.evaluate(Wrapped(onehot_from_channel0(2), 4), "m")
    assert m["Precision"][1] == pytest.approx(100 * 4 / 7, abs=1e-3)
    assert m["Recall"][1] == pytest.approx(100.0, abs=1e-3)
    assert m["Precision"][0] == pytest.approx(100.0, abs=1e-3)  # every predicted bg is bg
    assert m["Recall"][0] == pytest.approx(100 * 9 / 12, abs=1e-3)


# ------------------------------------------------------------ #166 regression MSE
def _reg_samples(n, seed=0):
    g = torch.Generator().manual_seed(seed)
    out = []
    for i in range(n):
        img = torch.randn(3, 1, 8, 8, generator=g) * (i + 1)  # very different errors
        out.append({"image": {"optical": img}, "target": torch.zeros(8, 8),
                    "metadata": {"filename": f"r{i}"}})
    return out


def _true_mse(samples):
    return float(np.mean([(s["image"]["optical"][0, 0] ** 2).numpy() for s in samples]))


@pytest.mark.parametrize("batch_size", [1, 2, 4, 9])
def test_reg_mse_does_not_depend_on_batch_size(dist_env, tmp_path, batch_size):
    samples = _reg_samples(9)  # 9 samples: the last batch is partial for bs 2 and 4
    ev = RegEvaluator(loader(samples, ["v"], batch_size=batch_size), tmp_path,
                      torch.device("cpu"), inference_mode="whole")
    m, _ = ev.evaluate(Wrapped(channel0_as_value, 8), "m")
    assert m["MSE"] == pytest.approx(_true_mse(samples), rel=1e-5)
    assert m["RMSE"] == pytest.approx(np.sqrt(_true_mse(samples)), rel=1e-5)


def test_reg_mse_does_not_depend_on_world_size(dist_env, tmp_path, monkeypatch):
    """Simulate 2 ranks holding identical shards: all_reduce doubles every reduced value."""
    samples = _reg_samples(4)
    real = torch.distributed.all_reduce

    def twice(t, op=torch.distributed.ReduceOp.SUM, **kw):
        real(t, op=op, **kw)
        t.mul_(2)

    monkeypatch.setattr(torch.distributed, "all_reduce", twice)
    ev = RegEvaluator(loader(samples, ["v"], batch_size=2), tmp_path, torch.device("cpu"),
                      inference_mode="whole")
    m, _ = ev.evaluate(Wrapped(channel0_as_value, 8), "m")
    assert m["MSE"] == pytest.approx(_true_mse(samples), rel=1e-5)


# ------------------------------------------------------- #144 BandPadding metadata
def test_band_padding_meta_keeps_statistics_of_available_bands():
    meta = band_meta({"optical": ["B2", "B3", "B4", "B8"]},
                     {"optical": ["B4", "B3", "B2", "B5"]})  # reordered + B5 missing
    pad = BandPadding(**meta)
    out = pad.update_meta(copy.deepcopy(meta))
    # band_meta: mean = 10 * band index (B2=0, B3=10, B4=20), std 2, min 0, max 100
    fill = float(pad.fill_value)
    torch.testing.assert_close(out["data_mean"]["optical"], torch.tensor([20.0, 10.0, 0.0, fill]))
    torch.testing.assert_close(out["data_std"]["optical"], torch.tensor([2.0, 2.0, 2.0, 1.0]))
    torch.testing.assert_close(out["data_max"]["optical"], torch.tensor([100.0, 100.0, 100.0, fill]))
    assert out["data_bands"] == meta["encoder_bands"]


# ------------------------------------------------- #168 Prithvi single-temporal
def test_prithvi_single_temporal_keeps_patch_embedding():
    from hydra.utils import instantiate

    from tests.conftest import compose_cfg, no_download

    from tests.test_models import SEG_BASE

    # the path from the issue: Prithvi (weights loaded) -> SiamUPerNet calls
    # enforce_single_temporal(), then freezes the encoder (finetune=false)
    cfg = no_download(compose_cfg(SEG_BASE + ["encoder=prithvi", "decoder=seg_siamupernet_conc"]))
    enc = instantiate(cfg.encoder)
    with torch.no_grad():  # stand-in for loaded pretrained weights
        enc.patch_embed.proj.weight.normal_()
        enc.patch_embed.proj.bias.normal_()
    w, b = enc.patch_embed.proj.weight.clone(), enc.patch_embed.proj.bias.clone()
    instantiate(cfg.decoder, encoder=enc)
    assert enc.num_frames == 1
    torch.testing.assert_close(enc.patch_embed.proj.weight, w)
    torch.testing.assert_close(enc.patch_embed.proj.bias, b)
    x = {"optical": torch.randn(1, enc.in_chans, 1, enc.input_size, enc.input_size)}
    with torch.no_grad():
        feats = enc(x)
    assert all(torch.isfinite(f).all() for f in feats)


# ------------------------------------------------ #157 no machine-specific paths
def test_dataset_configs_have_no_absolute_root_paths():
    bad = []
    for f in sorted((REPO / "configs" / "dataset").glob("*.yaml")):
        root = str(yaml.safe_load(f.read_text()).get("root_path", ""))
        if root.startswith("/"):
            bad.append(f"{f.name}: {root}")
    assert not bad, bad


# --------------------------------------------------------- #171 frozen encoder mode
@pytest.mark.parametrize("finetune", [False, True])
def test_frozen_encoder_stays_in_eval_mode(finetune):
    """model.train() must not switch a frozen encoder back to training mode."""
    import torch.nn as nn

    from pangaea.decoders.base import Decoder

    class TinyEncoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.bn = nn.BatchNorm2d(3)
            self.drop = nn.Dropout(0.5)

        def forward(self, x):
            return self.drop(self.bn(x))

    class TinyDecoder(Decoder):
        def __init__(self, encoder, finetune):
            super().__init__(encoder=encoder, num_classes=2, finetune=finetune)
            self.head = nn.Conv2d(3, 2, 1)

    model = TinyDecoder(TinyEncoder(), finetune=finetune)
    model.train()

    assert model.training and model.head.training
    assert all(m.training == finetune for m in model.encoder.modules())

    # A frozen encoder must give deterministic features and keep its BN statistics.
    if not finetune:
        x = torch.randn(4, 3, 8, 8)
        stats = model.encoder.bn.running_mean.clone()
        assert torch.equal(model.encoder(x), model.encoder(x))
        assert torch.equal(model.encoder.bn.running_mean, stats)

    model.eval()
    assert not any(m.training for m in model.modules())
