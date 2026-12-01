"""GeoBench loaders run on the vendored reader (no `geobench` package, no pip at import).

Each GeoBench dataset config is instantiated on a tiny synthetic dataset written in the
GEO-Bench v1.0 HDF5 layout. Band names and label kind are taken from the loader itself,
so a loader asking for a band the reader cannot resolve fails here.

Equivalence with the real geobench==1.0.0 on real data (mEuroSAT, mBigEarthNet) and on
synthetic classification / multi-label / segmentation samples was checked separately
with the official package; this file guards the behaviour without that dependency.
"""

import ast
import importlib
import json
import os
import pickle
import re
import sys

import h5py
import numpy as np
import pytest
import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf

from pangaea.datasets.geobench import geobench_reader
from tests.conftest import REPO

GEOBENCH_CONFIGS = sorted(
    p.stem for p in (REPO / "configs" / "dataset").glob("*.yaml")
    if "datasets.geobench." in p.read_text() and p.stem != "mpv4ger"  # mpv4ger: tortilla
)


class FakeBandInfo:  # stands in for geobench.SpectralBand inside the pickle
    def __init__(self, name, alt_names=()):
        self.name = name
        self.alt_names = tuple(alt_names)
        self.spatial_resolution = 10


def write_sample(path, band_names, size, label, seg_label=None, dtype=np.uint16):
    rng = np.random.default_rng(abs(hash(path.name)) % 2**32)
    attrs, order = {}, []
    with h5py.File(path, "w") as fp:
        for i, name in enumerate(band_names):
            key = f"band_{i}"
            fp.create_dataset(key, data=rng.integers(0, 3000, (size, size)).astype(dtype))
            attrs[key] = dict(date=None, date_id=None, spatial_resolution=10,
                              band_info=FakeBandInfo(name), meta_info=None, transform=None, crs=None)
            order.append(key)
        if seg_label is not None:
            fp.create_dataset("label", data=seg_label)
            attrs["label"] = dict(date=None, date_id=None, spatial_resolution=10,
                                  band_info=FakeBandInfo("label"), meta_info=None, transform=None, crs=None)
            order.append("label")
        else:
            attrs["label"] = label
        attrs["bands_order"] = order
        fp.attrs["pickle"] = str(pickle.dumps(attrs))  # same encoding as geobench


def loader_contract(target: str):
    """(requested band names, label kind) read from the loader's __getitem__ source."""
    module = importlib.import_module(target.rsplit(".", 1)[0])
    src = open(module.__file__).read()
    tree = ast.parse(src)
    tuples = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            if node.targets[0].id in ("all_band_names", "rgb_bands"):
                tuples[node.targets[0].id] = ast.literal_eval(node.value)
    which = re.search(r'pack_to_3d\(band_names=BAND_SETS\["(\w+)"\]\)', src).group(1)
    bands = tuples["all_band_names" if which == "all" else "rgb_bands"]
    if "sample.label.data" in src:
        kind = "seg"
    elif "float32" in src.split("def __getitem__")[1]:
        kind = "multilabel"
    else:
        kind = "cls"
    return list(bands), kind


@pytest.mark.parametrize("dataset", GEOBENCH_CONFIGS)
def test_geobench_loader_builds_without_geobench_package(dataset, tmp_path, monkeypatch):
    monkeypatch.setenv("GEO_BENCH_DIR", str(tmp_path))
    cfg = OmegaConf.load(REPO / "configs" / "dataset" / f"{dataset}.yaml")
    cfg.root_path = str(tmp_path / dataset)
    cfg.auto_download = False
    bands, kind = loader_contract(cfg._target_)
    size, n_cls = int(cfg.img_size), int(cfg.num_classes)
    root = tmp_path / dataset
    root.mkdir()
    partition = {s: [f"{s}_{i}" for i in range(2)] for s in ("train", "valid", "test")}
    (root / "default_partition.json").write_text(json.dumps(partition))
    for names in partition.values():
        for name in names:
            label = list(np.eye(n_cls, dtype=int)[1]) if kind == "multilabel" else 1
            seg = np.random.randint(0, max(n_cls, 2), (size, size)).astype(np.uint8) if kind == "seg" else None
            write_sample(root / f"{name}.hdf5", bands, size, label, seg)

    for split in ("train", "val", "test"):
        ds = instantiate(cfg, split=split)
        assert len(ds) == 2
        s = ds[0]
        img = next(iter(s["image"].values()))
        assert img.shape[-2:] == (size, size)
        assert img.shape[0] == len(cfg.bands[next(iter(s["image"]))]) or img.shape[0] == len(bands)
        if kind == "seg":
            assert s["target"].shape == (size, size)
        elif kind == "multilabel":
            assert s["target"].shape == (n_cls,)
        else:
            assert s["target"].ndim == 0


def test_no_geobench_or_pip_at_import():
    for p in (REPO / "pangaea" / "datasets" / "geobench").glob("*.py"):
        src = p.read_text()
        assert "pip" not in src.replace("geobench_reader", "") or p.name == "geobench_reader.py", p.name
        assert not re.search(r"^\s*import geobench\s*$", src, re.M), p.name


def test_reader_never_executes_pickled_code(tmp_path):
    marker = tmp_path / "pwned"

    class Evil:
        def __reduce__(self):
            return (os.system, (f"touch {marker}",))

    path = tmp_path / "evil.hdf5"
    with h5py.File(path, "w") as fp:
        fp.create_dataset("band_0", data=np.zeros((4, 4), np.uint16))
        attrs = {"band_0": dict(date=None, band_info=FakeBandInfo("Red"), payload=Evil()),
                 "bands_order": ["band_0"], "label": 0}
        fp.attrs["pickle"] = str(pickle.dumps(attrs))
    sample = geobench_reader.load_sample_hdf5(path)
    assert not marker.exists(), "pickled callable was executed"
    image, names = sample.pack_to_3d(["Red"])
    assert image.shape == (4, 4, 1) and names == ["Red"]


def test_reader_band_selection_and_errors(tmp_path):
    path = tmp_path / "s.hdf5"
    with h5py.File(path, "w") as fp:
        attrs, order = {}, []
        for i, (name, alt, shape) in enumerate([("04 - Red", ("red",), (8, 8)),
                                                ("03 - Green", ("green",), (8, 8)),
                                                ("09 - Water vapour", (), (4, 4))]):
            fp.create_dataset(f"b{i}", data=np.full(shape, i, np.uint16))
            attrs[f"b{i}"] = dict(date=None, band_info=FakeBandInfo(name, alt))
            order.append(f"b{i}")
        attrs["bands_order"], attrs["label"] = order, [0, 1]
        fp.attrs["pickle"] = str(pickle.dumps(attrs))
    s = geobench_reader.load_sample_hdf5(path)
    img, names = s.pack_to_3d(["green", "04 - Red"])  # alt name + order of request
    assert names == ["03 - Green", "04 - Red"] and img[0, 0].tolist() == [1, 0]
    assert s.label == [0, 1] and s.sample_name == "s"
    with pytest.raises(ValueError, match="different shapes"):
        s.pack_to_3d(["red", "09 - Water vapour"])  # geobench: no resample -> error
    with pytest.raises(ValueError, match="not in sample"):
        s.pack_to_3d(["NIR"])


def test_reader_split_handling(tmp_path):
    (tmp_path / "default_partition.json").write_text(json.dumps({"train": ["a"], "valid": ["b", "c"]}))
    task = geobench_reader.load_task_specs(tmp_path)
    assert len(task.get_dataset(split="valid")) == 2
    assert len(task.get_dataset()) == 3
    with pytest.raises(ValueError, match="Invalid split"):
        task.get_dataset(split="test")


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
