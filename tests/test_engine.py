"""Evaluators, sliding inference, preprocessing and visualizer: the code that produces
every number in the benchmark. Pure CPU, no data, no weights."""

import logging

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader

from pangaea.engine.data_preprocessor import BandFilter, BandPadding, NormalizeMeanStd
from pangaea.engine.evaluator import Evaluator, RegEvaluator, SegEvaluator
from pangaea.utils.collate_fn import get_collate_fn

# --------------------------------------------------------------------- helpers


class ListDataset(torch.utils.data.Dataset):
    def __init__(self, samples, classes, ignore_index=-1, split="test", name="Fake"):
        self.samples = samples
        self.classes = classes
        self.ignore_index = ignore_index
        self.split = split
        self.dataset_name = name

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        s = self.samples[i]
        return {
            "image": {k: v.clone() for k, v in s["image"].items()},
            "target": s["target"].clone(),
            "metadata": dict(s["metadata"]),
        }


def loader(samples, classes, batch_size=2, **kw):
    ds = ListDataset(samples, classes, **kw)
    return DataLoader(ds, batch_size=batch_size, collate_fn=get_collate_fn(["optical"]))


class _Enc:
    def __init__(self, input_size):
        self.input_size = input_size


class _Module(torch.nn.Module):
    def __init__(self, fn, input_size):
        super().__init__()
        self.fn = fn
        self.encoder = _Enc(input_size)
        self.dummy = torch.nn.Parameter(torch.zeros(1))

    def forward(self, img, output_shape=None):
        return self.fn(img, output_shape)


class Wrapped(torch.nn.Module):
    """Mimics DistributedDataParallel: evaluators use model.module.encoder.input_size."""

    def __init__(self, fn, input_size=32):
        super().__init__()
        self.module = _Module(fn, input_size)

    def forward(self, img, output_shape=None):
        return self.module(img, output_shape)


def onehot_from_channel0(num_classes):
    """'Model' whose prediction is the class index written in input channel 0."""

    def fn(img, output_shape):
        cls = img["optical"][:, 0, 0].round().long().clamp(0, num_classes - 1)
        return torch.nn.functional.one_hot(cls, num_classes).permute(0, 3, 1, 2).float()

    return fn


def expected_seg_metrics(preds, targets, n, ignore):
    p = np.concatenate([x.ravel() for x in preds])
    t = np.concatenate([x.ravel() for x in targets])
    keep = t != ignore
    p, t = p[keep], t[keep]
    ious = []
    for c in range(n):
        inter = np.sum((p == c) & (t == c))
        union = np.sum((p == c) | (t == c))
        ious.append(100 * inter / union if union else 0.0)
    return np.array(ious), 100 * np.mean(p == t)


def seg_samples(n=4, H=64, W=96, n_cls=3, ignore=-1, seed=0):
    g = torch.Generator().manual_seed(seed)
    samples, preds, targets = [], [], []
    for i in range(n):
        pred = torch.randint(0, n_cls, (H, W), generator=g)
        target = pred.clone()
        flip = torch.rand(H, W, generator=g) < 0.3
        target[flip] = torch.randint(0, n_cls, (int(flip.sum()),), generator=g)
        target[torch.rand(H, W, generator=g) < 0.1] = ignore
        img = torch.randn(4, 1, H, W, generator=g)
        img[0, 0] = pred.float()
        samples.append({"image": {"optical": img}, "target": target,
                        "metadata": {"filename": f"tile_{i}.tif"}})
        preds.append(pred.numpy())
        targets.append(target.numpy())
    return samples, preds, targets


# ------------------------------------------------------------ sliding inference


@pytest.mark.parametrize("H,W", [(300, 500), (500, 300), (224, 224), (256, 700)])
@pytest.mark.parametrize("max_batch", [None, 1, 3])
def test_sliding_inference_reassembles_tiles_exactly(H, W, max_batch):
    """Identity 'model': stitched output must equal the input.

    Catches the tile-index bug fixed in the PR (pred[:, h*i+j] -> pred[:, w*i+j]),
    which only shows on non-square images.
    """
    img = {"optical": torch.randn(2, 5, 1, H, W)}
    original = img["optical"].clone()
    ident = _Module(lambda x, output_shape: x["optical"][:, :, 0], 224)
    out = Evaluator.sliding_inference(ident, img, 224, output_shape=None, max_batch=max_batch)
    assert out.shape == (2, 5, H, W)
    torch.testing.assert_close(out, original[:, :, 0])


def test_sliding_inference_does_not_mutate_input():
    img = {"optical": torch.randn(1, 3, 1, 300, 500)}
    ref = img["optical"]
    ident = _Module(lambda x, output_shape: x["optical"][:, :, 0], 224)
    Evaluator.sliding_inference(ident, img, 224)
    assert img["optical"] is ref and img["optical"].shape == (1, 3, 1, 300, 500)


# ------------------------------------------------------------- SegEvaluator


@pytest.mark.parametrize("mode", ["whole", "sliding"])
def test_seg_evaluator_matches_independent_computation(dist_env, tmp_path, mode):
    n_cls, ignore = 3, -1
    samples, preds, targets = seg_samples(n_cls=n_cls, ignore=ignore)
    ev = SegEvaluator(
        loader(samples, ["a", "b", "c"]), tmp_path, torch.device("cpu"),
        inference_mode=mode, sliding_inference_batch=4,
    )
    metrics, _ = ev.evaluate(Wrapped(onehot_from_channel0(n_cls), 32), "m")
    ious, acc = expected_seg_metrics(preds, targets, n_cls, ignore)
    np.testing.assert_allclose(metrics["IoU"], ious, atol=1e-3)
    assert metrics["mIoU"] == pytest.approx(ious.mean(), abs=1e-3)
    assert metrics["mAcc"] == pytest.approx(acc, abs=1e-3)


def test_seg_ignore_index_class_excluded_from_mean(dist_env, tmp_path):
    """ignore_index can also be a real class id (PR #133 semantics): excluded from means."""
    samples, preds, targets = seg_samples(n_cls=3, ignore=0)
    ev = SegEvaluator(loader(samples, ["bg", "b", "c"], ignore_index=0), tmp_path,
                      torch.device("cpu"), inference_mode="whole")
    metrics, _ = ev.evaluate(Wrapped(onehot_from_channel0(3)), "m")
    assert len(metrics["IoU"]) == 2


def test_visualization_does_not_change_seg_metrics(dist_env, tmp_path):
    samples, _, _ = seg_samples()
    kw = dict(device=torch.device("cpu"), inference_mode="sliding", sliding_inference_batch=4)
    m_off, _ = SegEvaluator(loader(samples, ["a", "b", "c"]), tmp_path / "off", **kw).evaluate(
        Wrapped(onehot_from_channel0(3)), "m")
    m_on, _ = SegEvaluator(
        loader(samples, ["a", "b", "c"]), tmp_path / "on", save_predictions=True,
        save_visualizations=True, max_samples_to_visualize=3, **kw,
    ).evaluate(Wrapped(onehot_from_channel0(3)), "m")
    assert m_on == m_off
    assert len(list((tmp_path / "on" / "predictions").glob("*.tif"))) == 3
    assert len(list((tmp_path / "on" / "visualizations").glob("*.png"))) == 3


def test_saved_seg_prediction_is_full_resolution_argmax(dist_env, tmp_path):
    import tifffile

    samples, preds, _ = seg_samples(n=2)
    ev = SegEvaluator(loader(samples, ["a", "b", "c"]), tmp_path, torch.device("cpu"),
                      inference_mode="sliding", save_predictions=True)
    ev.evaluate(Wrapped(onehot_from_channel0(3)), "m")
    for i, p in enumerate(preds):
        saved = tifffile.imread(tmp_path / "predictions" / f"tile_{i}.tif")
        np.testing.assert_array_equal(saved, p)


# ------------------------------------------------------------- RegEvaluator


def reg_samples(n=4, H=64, W=64, seed=0):
    g = torch.Generator().manual_seed(seed)
    out = []
    for i in range(n):
        img = torch.randn(3, 1, H, W, generator=g)
        target = torch.rand(H, W, generator=g) * 10
        out.append({"image": {"optical": img}, "target": target,
                    "metadata": {"filename": f"reg_{i}.tif"}})
    return out


def channel0_as_value(img, output_shape):
    return img["optical"][:, :1, 0]


def test_reg_evaluator_mse(dist_env, tmp_path):
    samples = reg_samples()
    ev = RegEvaluator(loader(samples, ["v"], batch_size=1), tmp_path, torch.device("cpu"),
                      inference_mode="whole")
    metrics, _ = ev.evaluate(Wrapped(channel0_as_value), "m")
    per_batch = [float(((s["image"]["optical"][0, 0] - s["target"]) ** 2).mean()) for s in samples]
    assert metrics["MSE"] == pytest.approx(np.mean(per_batch), rel=1e-5)
    assert metrics["RMSE"] == pytest.approx(np.sqrt(np.mean(per_batch)), rel=1e-5)


def test_reg_visualizer_saves_each_sample_once(dist_env, tmp_path):
    """max_samples_to_visualize=4 on 4 samples must give 4 distinct files.

    RegEvaluator.evaluate contains the visualization block twice (merge artifact),
    so every sample is saved twice and the budget runs out after 2 samples.
    """
    samples = reg_samples(n=4)
    ev = RegEvaluator(loader(samples, ["v"], batch_size=1), tmp_path, torch.device("cpu"),
                      inference_mode="whole", save_predictions=True,
                      max_samples_to_visualize=4)
    ev.evaluate(Wrapped(channel0_as_value), "m")
    saved = sorted(p.stem for p in (tmp_path / "predictions").glob("*.tif"))
    assert saved == [f"reg_{i}" for i in range(4)]


# ---------------------------------------------------------------- visualizer


def test_visualizer_rank_nonzero_writes_nothing(dist_env, tmp_path, monkeypatch):
    monkeypatch.setenv("RANK", "1")
    samples, _, _ = seg_samples(n=2)
    ev = SegEvaluator(loader(samples, ["a", "b", "c"]), tmp_path, torch.device("cpu"),
                      inference_mode="whole", save_predictions=True, save_visualizations=True)
    ev.evaluate(Wrapped(onehot_from_channel0(3)), "m")
    assert not list(tmp_path.rglob("*.tif")) and not list(tmp_path.rglob("*.png"))


def test_visualizer_overwrite_false_uses_step_subdirs(dist_env, tmp_path):
    samples, _, _ = seg_samples(n=2)
    ev = SegEvaluator(loader(samples, ["a", "b", "c"]), tmp_path, torch.device("cpu"),
                      inference_mode="whole", save_predictions=True, overwrite=False)
    ev.evaluate(Wrapped(onehot_from_channel0(3)), "epoch_0")
    ev.evaluate(Wrapped(onehot_from_channel0(3)), "epoch_1")
    assert {p.name for p in (tmp_path / "predictions").iterdir()} == {"epoch_0", "epoch_1"}


def test_saved_predictions_are_georeferenced(dist_env, tmp_path):
    """test.yaml documents save_predictions as 'GeoTIFF (... same name as input)'.

    The visualizer writes with tifffile and never receives the input's transform/CRS,
    so the outputs cannot be overlaid on the source imagery.
    """
    import rasterio

    samples, _, _ = seg_samples(n=1)
    ev = SegEvaluator(loader(samples, ["a", "b", "c"]), tmp_path, torch.device("cpu"),
                      inference_mode="whole", save_predictions=True)
    ev.evaluate(Wrapped(onehot_from_channel0(3)), "m")
    with rasterio.open(next((tmp_path / "predictions").glob("*.tif"))) as src:
        if src.crs is None:
            pytest.xfail("saved predictions carry no CRS/transform (plain TIFF)")


# ------------------------------------------------------------- preprocessing


def band_meta(data_bands, enc_bands):
    def stats(v):
        return {k: torch.tensor([v] * len(b), dtype=torch.float) for k, b in data_bands.items()}

    return {
        "data_bands": {k: list(v) for k, v in data_bands.items()},
        "encoder_bands": enc_bands,
        "data_mean": {k: torch.arange(len(b), dtype=torch.float) * 10 for k, b in data_bands.items()},
        "data_std": stats(2.0),
        "data_min": stats(0.0),
        "data_max": stats(100.0),
        "data_img_size": 8,
        "encoder_input_size": 8,
    }


def run_chain(meta, image):
    data = {"image": image, "target": torch.zeros(8, 8, dtype=torch.long), "metadata": {}}
    for cls in (BandFilter, NormalizeMeanStd, BandPadding):
        p = cls(**meta)
        data = p(data)
        meta = p.update_meta(meta)
    return data


def test_band_filter_and_padding_reorder_and_normalize_per_band():
    data_bands = {"optical": ["B2", "B3", "B4", "B8"]}
    enc_bands = {"optical": ["B4", "B3", "B2", "B5"]}  # reordered + one missing band
    meta = band_meta(data_bands, enc_bands)
    # band i holds exactly its own mean -> must normalize to 0; value encodes identity
    img = torch.stack([torch.full((1, 8, 8), float(i * 10)) for i in range(4)])
    img += torch.arange(4).view(4, 1, 1, 1) * 2  # +1 std, so normalized value == 1
    out = run_chain(meta, {"optical": img})["image"]["optical"]
    assert out.shape == (4, 1, 8, 8)
    torch.testing.assert_close(out[:3], torch.stack([torch.full((1, 8, 8), 2.0),
                                                     torch.full((1, 8, 8), 1.0),
                                                     torch.full((1, 8, 8), 0.0)]))
    assert torch.all(out[3] == 0), "missing band B5 must be zero-filled"


def test_encoder_only_modality_is_zero_filled_and_reported(caplog):
    """New in the PR: an encoder modality absent from the dataset (e.g. CROMA-joint's SAR
    on an optical-only dataset) is silently zero-filled instead of raising.

    That changes benchmark semantics, so at minimum it should be logged.
    """
    meta = band_meta({"optical": ["B2", "B3"]}, {"optical": ["B2", "B3"], "sar": ["VV", "VH"]})
    with caplog.at_level(logging.WARNING):
        out = run_chain(meta, {"optical": torch.randn(2, 1, 8, 8)})["image"]
    assert set(out) == {"optical", "sar"}
    assert out["sar"].shape == (2, 1, 8, 8) and torch.all(out["sar"] == 0)
    if "sar" not in caplog.text.lower():
        pytest.xfail("zero-filled modality is not logged/warned")
