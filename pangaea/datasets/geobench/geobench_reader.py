"""Minimal, dependency-free reader for GEO-Bench v1.0 datasets (HDF5 format).

Replaces the `geobench` package (pip `geobench==1.0.0`), which cannot be a dependency of
this project: it pins pandas<2, huggingface_hub<0.20 and Python<3.13. Only the part of its
API that the PANGAEA loaders use is reproduced, with the same semantics:

    task = load_task_specs(dataset_dir)
    split = task.get_dataset(split="train" | "valid" | "test")
    sample = split[i]
    image, band_names = sample.pack_to_3d(band_names=(...))   # (H, W, C) numpy array
    sample.label        # int / list / ndarray, or a band object with `.data` (segmentation)
    sample.sample_name

Semantics follow geobench 1.0.0 (`dataset.py`): samples are listed by
`<partition>_partition.json`; every band stored in the sample file is loaded; bands are
selected by `band_info.name` or any of its `alt_names`; all selected bands must share one
shape (no resampling) and one date; channels are concatenated in the requested order.

Sample metadata is a pickle. It is read with an allow-list unpickler: numpy arrays/dtypes
and dates are rebuilt, every other class (geobench's BandInfo, Affine, CRS, ...) becomes an
inert attribute holder, so loading a sample never imports or runs foreign code.
"""

from __future__ import annotations

import ast
import datetime
import importlib
import io
import json
import pickle
from pathlib import Path
from typing import Any, Sequence

import h5py
import numpy as np

_ALLOWED = {
    ("numpy.core.multiarray", "_reconstruct"),
    ("numpy._core.multiarray", "_reconstruct"),
    ("numpy.core.multiarray", "scalar"),
    ("numpy._core.multiarray", "scalar"),
    ("numpy", "ndarray"),
    ("numpy", "dtype"),
    ("datetime", "date"),
    ("datetime", "datetime"),
    ("collections", "OrderedDict"),
}


class _Record:
    """Inert stand-in for any pickled class outside the allow-list."""

    def __init__(self, *args, **kwargs):
        self._args = args
        self.__dict__.update(kwargs)

    def __setstate__(self, state):
        if isinstance(state, tuple) and len(state) == 2:  # (dict_state, slots_state)
            state = {**(state[0] or {}), **(state[1] or {})}
        if isinstance(state, dict):
            self.__dict__.update(state)
        else:
            self._state = state


class _SafeUnpickler(pickle.Unpickler):
    _records: dict[tuple[str, str], type] = {}

    def find_class(self, module: str, name: str):
        if (module, name) in _ALLOWED:
            return getattr(importlib.import_module(module), name)
        key = (module, name)
        if key not in self._records:
            self._records[key] = type(name, (_Record,), {"_module": module})
        return self._records[key]


def _load_attrs(raw: Any) -> dict:
    if isinstance(raw, str):  # geobench stores str(pickle.dumps(...)), i.e. a bytes literal
        raw = ast.literal_eval(raw)
    return _SafeUnpickler(io.BytesIO(bytes(raw))).load()


class Band:
    """Mirror of geobench.Band: `.data` plus the pickled attributes."""

    def __init__(self, data: np.ndarray, band_info: Any = None, date: Any = None, **attrs):
        self.data = data
        self.band_info = band_info
        self.date = date
        for k, v in attrs.items():
            setattr(self, k, v)

    @property
    def names(self) -> tuple[str, ...]:
        info = self.band_info
        if info is None:
            return ()
        return (info.name, *tuple(getattr(info, "alt_names", ()) or ()))


class Sample:
    def __init__(self, bands: list[Band], label: Any, sample_name: str) -> None:
        self.bands = bands
        self.label = label
        self.sample_name = sample_name
        self.dates = sorted({b.date for b in bands}, key=lambda d: (d is not None, d))
        # name/alt-name -> band, first occurrence wins (as geobench's ordered band map)
        self._by_name: dict[str, Band] = {}
        for band in bands:
            for n in band.names:
                self._by_name.setdefault(n, band)

    def pack_to_3d(self, band_names: Sequence[str]) -> tuple[np.ndarray, list[str]]:
        if len(self.dates) != 1:
            raise ValueError(
                f"{self.sample_name}: pack_to_3d needs a single-date sample, found {len(self.dates)} dates"
            )
        arrays, names = [], []
        for name in band_names:
            band = self._by_name.get(name)
            if band is None:
                raise ValueError(f"{self.sample_name}: band {name!r} not in sample")
            data = band.data if band.data.ndim == 3 else band.data[:, :, None]
            arrays.append(data)
            names.append(band.band_info.name)
        shapes = {a.shape[:2] for a in arrays}
        if len(shapes) != 1:
            raise ValueError(
                f"{self.sample_name}: bands have different shapes {shapes}; geobench "
                "pack_to_3d without resample raises here too"
            )
        return np.concatenate(arrays, axis=2), names


def load_sample_hdf5(path: Path) -> Sample:
    with h5py.File(path, "r") as fp:
        attrs = _load_attrs(fp.attrs["pickle"])
        order = attrs.get("bands_order", list(fp.keys()))
        bands, label = [], None
        for key in order:
            band = Band(data=np.array(fp[key]), **attrs[key])
            if key.startswith("label"):
                label = band
            else:
                bands.append(band)
    if label is None:
        label = attrs["label"]
    return Sample(bands=bands, label=label, sample_name=path.stem)


class GeoBenchSplit:
    def __init__(self, dataset_dir: Path, sample_names: list[str]) -> None:
        self.dataset_dir = dataset_dir
        self.sample_names = sample_names

    def __len__(self) -> int:
        return len(self.sample_names)

    def __getitem__(self, idx: int) -> Sample:
        return load_sample_hdf5(self.dataset_dir / f"{self.sample_names[idx]}.hdf5")


class GeoBenchTask:
    def __init__(self, dataset_dir: str | Path) -> None:
        self.dataset_dir = Path(dataset_dir)
        if not self.dataset_dir.exists():
            raise ValueError(f"dataset_dir {dataset_dir} does not exist.")

    def get_dataset(self, split: str | None = None, partition_name: str = "default") -> GeoBenchSplit:
        part_file = self.dataset_dir / f"{partition_name}_partition.json"
        if not part_file.exists():
            raise ValueError(f"Unknown partition {partition_name!r}: {part_file} not found")
        partition = json.loads(part_file.read_text())
        if split is None:
            names = [n for names in partition.values() for n in names]
        elif split in partition:
            names = partition[split]
        else:
            raise ValueError(f"Invalid split {split!r}; available: {list(partition)}")
        return GeoBenchSplit(self.dataset_dir, names)


def load_task_specs(dataset_dir: str | Path) -> GeoBenchTask:
    """Drop-in for geobench.load_task_specs (only get_dataset is needed by the loaders)."""
    return GeoBenchTask(dataset_dir)


__all__ = ["load_task_specs", "GeoBenchTask", "GeoBenchSplit", "Sample", "Band", "datetime"]
