"""AI4SmallFarms download and image/mask pairing, on tiny synthetic GeoTIFFs."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
import rasterio
import requests
import yaml
from hydra.utils import instantiate
from rasterio.transform import from_origin

from pangaea.datasets import ai4smallfarms
from tests.conftest import REPO

NAMES = [f"{i}_cambodia.tif" for i in range(5)]


def _write_tif(path, array):
    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(path, "w", driver="GTiff", height=8, width=8, count=len(array),
                       dtype=array.dtype, crs="EPSG:32648", interleave="pixel",
                       transform=from_origin(500000, 1300000, 10, 10)) as dst:
        dst.write(array)


def _write_split(root, folder, masks):
    """Tile i has value i in its image and i foreground pixels in its mask."""
    for i, name in enumerate(NAMES):
        _write_tif(root / folder / "images" / name, np.full((4, 8, 8), i, dtype=np.uint16))
        if name in masks:
            mask = np.zeros((1, 8, 8), dtype=np.uint8)
            mask.reshape(-1)[:i] = 255
            _write_tif(root / folder / "masks" / name, mask)


def _dataset(root, split="train"):
    cfg = yaml.safe_load((REPO / "configs" / "dataset" / "ai4smallfarms.yaml").read_text())
    return instantiate(cfg, split=split, root_path=str(root))


def _pairs(ds):
    """{file name: (tile id read from the image, tile id read from the mask)}"""
    samples = [ds[i] for i in range(len(ds))]
    return {s["metadata"]["filename"]: (int(s["image"]["optical"][0, 0, 0, 0]),
                                        int(s["target"].sum())) for s in samples}


def test_image_without_mask_is_skipped_and_the_rest_stay_paired(tmp_path):
    _write_split(tmp_path / "sentinel-2-asia", "train", masks=set(NAMES) - {NAMES[2]})
    with pytest.warns(UserWarning, match="skipping 1 image.*2_cambodia.tif"):
        ds = _dataset(tmp_path)
    assert len(ds) == len(ds.image_list) == len(ds.mask_list) == 4
    assert _pairs(ds) == {NAMES[i]: (i, i) for i in (0, 1, 3, 4)}


def test_complete_split_keeps_every_pair(tmp_path, recwarn):
    _write_split(tmp_path / "sentinel-2-asia", "train", masks=set(NAMES))
    assert _pairs(_dataset(tmp_path)) == {n: (i, i) for i, n in enumerate(NAMES)}
    assert not [w for w in recwarn if "AI4SmallFarms" in str(w.message)]


def test_download_reports_404s_and_loads_the_remaining_pairs(tmp_path, monkeypatch):
    server = tmp_path / "server"
    for folder in ("train", "validate", "test"):
        _write_split(server / "sentinel-2-asia", folder, masks=set(NAMES))
    files = sorted(server.rglob("*.tif"))
    gone = {"sentinel-2-asia/train/masks/1_cambodia.tif",
            "sentinel-2-asia/validate/masks/3_cambodia.tif"}
    listing = [{"directoryLabel": f.parent.relative_to(server).as_posix(),
                "dataFile": {"filename": f.name, "id": i}} for i, f in enumerate(files)]

    def response(status, content):
        r = requests.Response()
        r.status_code, r._content = status, content
        return r

    def get_dataset(doi):
        return response(200, json.dumps({"data": {"latestVersion": {"files": listing}}}).encode())

    def get_datafile(file_id, is_pid):
        path = files[file_id]
        if path.relative_to(server).as_posix() in gone:
            return response(404, b"")
        return response(200, path.read_bytes())

    monkeypatch.setattr(ai4smallfarms, "NativeApi",
                        lambda url: SimpleNamespace(get_dataset=get_dataset))
    monkeypatch.setattr(ai4smallfarms, "DataAccessApi",
                        lambda url: SimpleNamespace(get_datafile=get_datafile))

    root = tmp_path / "data"
    with pytest.warns(UserWarning) as record:
        train = _dataset(root)
    message = next(str(w.message) for w in record if "404" in str(w.message))
    assert "2 file(s)" in message
    assert all(path in message for path in gone)

    assert _pairs(train) == {NAMES[i]: (i, i) for i in (0, 2, 3, 4)}
    with pytest.warns(UserWarning, match="3_cambodia.tif"):
        assert _pairs(_dataset(root, "val")) == {NAMES[i]: (i, i) for i in (0, 1, 2, 4)}
    assert _pairs(_dataset(root, "test")) == {n: (i, i) for i, n in enumerate(NAMES)}
