"""CHC (canopy height change) loader on a tiny on-disk replica."""

import numpy as np
import pandas as pd
import pytest
import rasterio
import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf

from tests.conftest import REPO

S = 32  # patch size of the replica (1024 in the real dataset)


def _write(path, arr):
    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(path, "w", driver="GTiff", width=S, height=S, count=arr.shape[0],
                       dtype="float32", nodata=-1) as dst:
        dst.write(arr.astype(np.float32))


@pytest.fixture
def chc_root(tmp_path):
    rng = np.random.default_rng(0)
    rows = []
    # loc 1: 3 consecutive years (gap-filled to 6); loc 2: 2 images in 2019 (averaged);
    # loc 3: a single year (must be dropped)
    for loc, years in ((1, [2018, 2019, 2020]), (2, [2018, 2019, 2019]), (3, [2018])):
        for k, yr in enumerate(years):
            fname = f"{loc}_{yr}_{k}.tif"
            _write(tmp_path / "planetscope" / fname, rng.uniform(100, 3000, (4, S, S)))
            rows.append({"sample_loc_id": loc, "year": yr, "split": "train",
                         "fname_planetscope": fname})
        diff = rng.uniform(-5, 5, (S, S))
        hmax = np.full((S, S), 20.0)
        hmax[:, : S // 2] = 1.0  # left half: low vegetation -> masked
        var = np.full((S, S), 0.25)
        diff[0, -1] = np.nan  # invalid pixel
        _write(tmp_path / "chm_diff" / f"{loc}.tif", np.stack([diff, hmax, var]))
    pd.DataFrame(rows).to_csv(tmp_path / "index.csv", index=False)
    return tmp_path


def _dataset(root, **over):
    cfg = OmegaConf.load(REPO / "configs" / "dataset" / "chc.yaml")
    cfg.root_path, cfg.img_size, cfg.auto_download = str(root), S, False
    for k, v in over.items():
        cfg[k] = v
    return instantiate(cfg, split="train")


def test_chc_sample_layout_and_masking(chc_root):
    ds = _dataset(chc_root)
    assert len(ds) == 2  # the single-year location is dropped
    s = ds[0]
    img, target = s["image"]["optical"], s["target"]
    assert img.shape == (4, 6, S, S) and target.shape == (S, S) and s["weights"].shape == (S, S)
    assert (img[:, 3:] == -1).all(), "missing years are filled with nodata"
    masked = target == ds.ignore_index
    assert masked[:, : S // 2].all(), "low-vegetation pixels must be ignored"
    assert masked[0, -1], "invalid (NaN) pixel must be ignored"
    assert torch.isfinite(target).all() and (target[~masked].abs() <= 5).all()
    assert (s["weights"][masked] == 0).all()


def test_chc_averages_images_of_the_same_year(chc_root):
    ds = _dataset(chc_root)
    s = ds[1]  # loc 2: two 2019 images
    with rasterio.open(chc_root / "planetscope" / "2_2019_1.tif") as a, \
            rasterio.open(chc_root / "planetscope" / "2_2019_2.tif") as b:
        mean = (a.read() + b.read()) / 2
    np.testing.assert_allclose(s["image"]["optical"][:, 1].numpy(), mean, rtol=1e-5)


def test_chc_oversampling_is_identical_across_processes(chc_root):
    a = _dataset(chc_root, oversampling_factor=3.0)
    b = _dataset(chc_root, oversampling_factor=3.0)
    assert len(a) == 6 and list(a.items) == list(b.items)
