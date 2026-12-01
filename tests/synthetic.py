"""Synthetic samples and datasets shaped exactly like the real PANGAEA datasets.

`fake_sample` builds a raw (pre-preprocessing) sample from a dataset config.
`SyntheticDataset` is a drop-in RawGeoFMDataset: point a real dataset config at it
with `dataset._target_=tests.synthetic.SyntheticDataset` and run.py works end to end
without any data on disk.
"""

import torch

from pangaea.datasets.base import RawGeoFMDataset

DET_KINDS = ("det",)


def _n_frames(ds_cfg) -> int:
    mt = ds_cfg.get("multi_temporal", False)
    return int(mt) if mt else 1


def fake_sample(
    ds_cfg, kind: str, generator: torch.Generator | None = None, frames: int | None = None
) -> dict:
    """kind in {seg, reg, cls, cls_ml, det}. `frames` overrides T (change detection: 2)."""
    g = generator
    H = W = int(ds_cfg.img_size)
    T = frames or _n_frames(ds_cfg)
    image = {}
    for mod, bands in ds_cfg.bands.items():
        mean = torch.tensor([float(m) for m in ds_cfg.data_mean[mod]])
        std = torch.tensor([float(s) for s in ds_cfg.data_std[mod]])
        x = torch.randn(len(bands), T, H, W, generator=g)
        image[mod] = x * std.view(-1, 1, 1, 1) + mean.view(-1, 1, 1, 1)
    n_cls = int(ds_cfg.num_classes)
    sample = {"image": image, "metadata": {}}
    if kind == "seg":
        sample["target"] = torch.randint(0, n_cls, (H, W), generator=g)
    elif kind == "reg":
        sample["target"] = torch.rand(H, W, generator=g) * 100
    elif kind == "cls":
        sample["target"] = torch.randint(0, n_cls, (), generator=g)
    elif kind == "cls_ml":
        sample["target"] = (torch.rand(n_cls, generator=g) > 0.7).float()
    elif kind == "det":
        n = int(torch.randint(0, 5, (), generator=g))
        xy = torch.rand(n, 2, generator=g) * (W - 40)
        wh = torch.rand(n, 2, generator=g) * 30 + 8
        sample["boxes"] = torch.cat([xy, xy + wh], dim=1)
        # label 0 is background for torchvision Faster R-CNN
        sample["labels"] = torch.randint(1, n_cls, (n,), generator=g)
    else:
        raise ValueError(kind)
    return sample


def kind_from_cfg(cfg) -> str:
    target = cfg.task.trainer._target_
    if "Det" in target:
        return "det"
    if "Reg" in target:
        return "reg"
    if "KNN" in target or "Linear" in target:
        return "cls_ml" if cfg.task.evaluator.get("multi_label", False) else "cls"
    return "seg"


class SyntheticDataset(RawGeoFMDataset):
    """Accepts every kwarg of the real dataset config and ignores the extra ones."""

    _SIZES = {"train": 8, "val": 4, "test": 4}

    def __init__(
        self, split: str, kind: str = "seg", img_size_override=None, frames=None, **kw
    ):
        base_keys = (
            "dataset_name multi_modal multi_temporal root_path classes num_classes "
            "ignore_index img_size bands distribution data_mean data_std data_min "
            "data_max download_url auto_download"
        ).split()
        base = {k: kw.get(k) for k in base_keys}
        if img_size_override:
            base["img_size"] = img_size_override
        super().__init__(split=split, **base)
        self.kind = kind
        self.frames = frames
        self._cfg = _AttrDict(base)

    def __len__(self):
        return self._SIZES[self.split]

    def __getitem__(self, i):
        seed = {"train": 0, "val": 10_000, "test": 20_000}[self.split] + i
        s = fake_sample(
            self._cfg, self.kind, torch.Generator().manual_seed(seed), self.frames
        )
        s["metadata"] = {"filename": f"{self.split}_{i:03d}.tif"}
        return s

    def download(self, *args, **kwargs):
        pass


class _AttrDict(dict):
    __getattr__ = dict.__getitem__

    def get(self, k, d=None):  # noqa: D401
        return dict.get(self, k, d)
