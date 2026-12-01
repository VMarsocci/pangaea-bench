"""Per-pixel loss weights / masking (PR #164) and ignore_index masking for regression."""

from types import SimpleNamespace

import pytest
import torch

from pangaea.engine.data_preprocessor import (
    ImportanceRandomCrop,
    RandomCrop,
    RandomResizedCrop,
    Resize,
)
from pangaea.engine.evaluator import RegEvaluator
from pangaea.engine.trainer import RegTrainer
from pangaea.utils.collate_fn import get_collate_fn
from pangaea.utils.losses import WeightedMSELoss
from tests.test_engine import Wrapped, channel0_as_value, loader

IGNORE = -9999.0
META = {"data_mean": {"optical": torch.zeros(2)}, "ignore_index": IGNORE,
        "class_distribution": torch.tensor([0.5, 0.5])}


# ------------------------------------------------------------------------- loss
def test_weighted_mse():
    p, t = torch.tensor([1.0, 2.0, 3.0]), torch.zeros(3)
    loss = WeightedMSELoss()
    assert loss(p, t) == pytest.approx(14 / 3)
    assert loss(p, t, weights=torch.tensor([1.0, 0.0, 1.0])) == pytest.approx(5.0)
    assert loss(p, t, weights=torch.tensor([2.0, 0.0, 0.0])) == pytest.approx(1.0)
    assert loss(p, t, weights=torch.zeros(3)) == 0  # no NaN when everything is masked


# ---------------------------------------------------------------------- trainer
def reg_trainer(criterion, ignore_index=IGNORE):
    """RegTrainer with only what compute_loss / compute_logging_metrics need."""
    tr = RegTrainer.__new__(RegTrainer)
    tr.criterion = criterion
    tr.train_loader = SimpleNamespace(dataset=SimpleNamespace(ignore_index=ignore_index))
    tr._criterion_accepts_weights = "weights" in __import__("inspect").signature(
        criterion.forward).parameters
    tr.training_metrics = {"MSE": SimpleNamespace(values=[], update=lambda v: tr.training_metrics["MSE"].values.append(v))}
    return tr


def batch():
    logits = torch.full((1, 1, 2, 2), 1.0, requires_grad=True)
    target = torch.tensor([[[0.0, 0.0], [IGNORE, 3.0]]])
    weights = torch.tensor([[[1.0, 0.0], [1.0, 1.0]]])
    return logits, target, weights


def test_reg_loss_ignores_ignore_index_without_weights():
    logits, target, weights = batch()
    loss = reg_trainer(torch.nn.MSELoss()).compute_loss(logits, target, weights=weights)
    assert loss.item() == pytest.approx((1 + 1 + 4) / 3)  # MSELoss takes no weights


def test_reg_loss_combines_weights_and_ignore_index():
    logits, target, weights = batch()
    loss = reg_trainer(WeightedMSELoss()).compute_loss(logits, target, weights=weights)
    assert loss.item() == pytest.approx((1 + 4) / 2)  # weight 0 and ignore_index both drop out
    loss.backward()
    assert torch.isfinite(logits.grad).all()


def test_reg_loss_all_pixels_ignored_is_zero_with_graph():
    logits = torch.ones(1, 1, 2, 2, requires_grad=True)
    loss = reg_trainer(torch.nn.MSELoss()).compute_loss(logits, torch.full((1, 2, 2), IGNORE))
    assert loss.item() == 0
    loss.backward()


def test_reg_logging_mse_skips_ignored_pixels():
    logits, target, _ = batch()
    tr = reg_trainer(torch.nn.MSELoss())
    tr.compute_logging_metrics(logits.detach(), target)
    assert tr.training_metrics["MSE"].values == [pytest.approx(2.0)]


# -------------------------------------------------------------------- evaluator
def test_reg_evaluator_skips_ignore_index_pixels(dist_env, tmp_path):
    target = torch.full((4, 4), 3.0)
    target[:2] = IGNORE
    samples = [{"image": {"optical": torch.zeros(1, 1, 4, 4)}, "target": target,
                "metadata": {"filename": "x"}}]
    ev = RegEvaluator(loader(samples, ["v"], batch_size=1, ignore_index=IGNORE), tmp_path,
                      torch.device("cpu"), inference_mode="whole")
    m, _ = ev.evaluate(Wrapped(channel0_as_value, 4), "m")
    assert m["MSE"] == pytest.approx(9.0)


# ---------------------------------------------------------------- preprocessing
def sample(h=8, w=8):
    target = torch.arange(h * w, dtype=torch.float).view(h, w)
    return {"image": {"optical": torch.randn(2, 1, h, w)}, "target": target.clone(),
            "weights": target.clone(), "metadata": {}}


def assert_aligned(out):
    assert out["weights"].shape == out["target"].shape
    keep = out["target"] != IGNORE
    torch.testing.assert_close(out["weights"][keep], out["target"][keep])


def test_random_crop_keeps_weights_aligned():
    torch.manual_seed(0)
    assert_aligned(RandomCrop(4, **META)(sample()))


def test_random_crop_padding_pads_weights_with_zero():
    out = RandomCrop((10, 12), pad_if_needed=True, **META)(sample(6, 8))
    assert out["target"].shape == out["weights"].shape == (10, 12)
    assert out["image"]["optical"].shape[-2:] == (10, 12)
    assert (out["weights"][out["target"] == IGNORE] == 0).all()
    assert_aligned(out)


def test_importance_random_crop_with_padding_runs():
    """Segmentation crop: integer target, ignore_index -1. Padding used to crash."""
    s = sample(6, 6)
    s["target"] = (s["target"] % 2).long()
    s["weights"] = torch.ones(6, 6)
    out = ImportanceRandomCrop(8, pad_if_needed=True, **{**META, "ignore_index": -1})(s)
    assert out["target"].shape == out["weights"].shape == (8, 8)
    assert ((out["weights"] == 0) == (out["target"] == -1)).all()


@pytest.mark.parametrize("resize_target", [True, False])
def test_random_resized_crop_keeps_target_and_weights_aligned(resize_target):
    torch.manual_seed(0)
    out = RandomResizedCrop(4, scale=(0.3, 0.6), resize_target=resize_target,
                            interpolation=0, **META)(sample(16, 16))
    if resize_target:
        assert out["target"].shape == (4, 4)
    else:  # target is cropped like the image, just not resized
        assert out["target"].shape[-2:] != (16, 16)
    assert out["weights"].shape == out["target"].shape


def test_resize_resizes_weights():
    out = Resize(4, **META)(sample(8, 8))
    assert out["weights"].shape == out["target"].shape == (4, 4)


# ---------------------------------------------------------------------- collate
def test_collate_stacks_weights_only_when_present():
    collate = get_collate_fn(["optical"])
    with_w = collate([sample(), sample()])
    assert with_w["weights"].shape == (2, 8, 8)
    plain = [{k: v for k, v in sample().items() if k != "weights"} for _ in range(2)]
    assert "weights" not in collate(plain)
