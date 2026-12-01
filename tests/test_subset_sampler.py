"""limited_label_train / limited_label_val subset selection (fixed for cls/det in the PR)."""

import logging
import random

import numpy as np
import pytest
import torch

from pangaea.utils.subset_sampler import get_subset_indices

LOG = logging.getLogger("sampler-test")


class FakeDS:
    split = "train"
    ignore_index = -1

    def __init__(self, items, num_classes=3):
        self.items = items
        self.num_classes = num_classes

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return self.items[i]


def cls_ds(n=200):
    g = torch.Generator().manual_seed(0)
    # imbalanced: 70% / 20% / 10%
    labels = torch.multinomial(torch.tensor([0.7, 0.2, 0.1]), n, replacement=True, generator=g)
    return FakeDS([{"target": l} for l in labels]), labels


def det_ds(n=120):
    g = torch.Generator().manual_seed(0)
    items = []
    for i in range(n):
        k = int(torch.randint(0, 4, (), generator=g))
        items.append({"labels": torch.randint(1, 3, (k,), generator=g),
                      "boxes": torch.zeros(k, 4)})
    return FakeDS(items)


def seg_ds(n=60):
    g = torch.Generator().manual_seed(0)
    return FakeDS([{"target": torch.randint(-1, 3, (16, 16), generator=g)} for _ in range(n)])


def reg_ds(n=60):
    g = torch.Generator().manual_seed(0)
    return FakeDS([{"target": torch.rand(8, 8, generator=g) * i} for i in range(n)])


def seed_all(s):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)


def check_indices(idx, n):
    idx = [int(i) for i in idx]
    assert len(set(idx)) == len(idx), "duplicate indices"
    assert all(0 <= i < n for i in idx)
    return idx


CASES = [
    ("linear_classification", "stratified", lambda: cls_ds()[0]),
    ("linear_classification", "random", lambda: cls_ds()[0]),
    ("object_detection", "stratified", det_ds),
    ("object_detection", "oversampled", det_ds),
    ("object_detection", "random", det_ds),
    ("segmentation", "stratified", seg_ds),
    ("segmentation", "oversampled", seg_ds),
    ("regression", "stratified", reg_ds),
]


@pytest.mark.parametrize("task,strategy,make", CASES, ids=[f"{t}-{s}" for t, s, _ in CASES])
@pytest.mark.parametrize("fraction", [0.1, 0.5])
def test_subset_size_and_validity(task, strategy, make, fraction):
    ds = make()
    seed_all(0)
    idx = check_indices(
        get_subset_indices(ds, task=task, strategy=strategy, label_fraction=fraction,
                           num_bins=3, logger=LOG), len(ds))
    # stratified keeps >=1 per bucket, so allow a small overshoot
    assert abs(len(idx) - fraction * len(ds)) <= max(0.1 * len(ds), 5), len(idx)


@pytest.mark.parametrize("task,strategy,make", CASES, ids=[f"{t}-{s}" for t, s, _ in CASES])
def test_subset_is_reproducible_with_seed(task, strategy, make):
    ds = make()
    runs = []
    for _ in range(2):
        seed_all(234)  # run.py calls fix_seed(cfg.seed) before subsetting
        runs.append(sorted(int(i) for i in get_subset_indices(
            ds, task=task, strategy=strategy, label_fraction=0.3, num_bins=3, logger=LOG)))
    assert runs[0] == runs[1]


def test_stratified_classification_preserves_class_ratios():
    ds, labels = cls_ds(1000)
    seed_all(0)
    idx = get_subset_indices(ds, task="linear_classification", strategy="stratified",
                             label_fraction=0.2, logger=LOG)
    full = np.bincount(labels.numpy(), minlength=3) / len(labels)
    sub = np.bincount(labels[list(idx)].numpy(), minlength=3) / len(idx)
    np.testing.assert_allclose(sub, full, atol=0.02)


def test_task_names_used_by_run_py_are_supported():
    """run.py passes the hydra task choice name (e.g. 'object_detection',
    'linear_classification_multi_label', 'knn_probe_multi_label')."""
    from tests.conftest import REPO

    tasks = sorted(p.stem for p in (REPO / "configs" / "task").glob("*.yaml"))
    unsupported = []
    for t in tasks:
        ds = det_ds() if t == "object_detection" else (
            FakeDS([{"target": (torch.rand(3) > 0.5).float()} for _ in range(30)])
            if "multi_label" in t else cls_ds(30)[0] if "class" in t or "knn" in t
            else seg_ds(30) if t in ("segmentation", "change_detection") else reg_ds(30))
        try:
            get_subset_indices(ds, task=t, strategy="stratified", label_fraction=0.5, logger=LOG)
        except Exception as e:  # noqa: BLE001
            unsupported.append(f"{t}: {type(e).__name__}: {str(e)[:80]}")
    assert not unsupported, unsupported


def test_multilabel_stratified_keeps_rare_labels():
    g = torch.Generator().manual_seed(0)
    rates = torch.tensor([0.6, 0.3, 0.02])  # label 2 is rare
    items = [{"target": (torch.rand(3, generator=g) < rates).float()} for _ in range(500)]
    ds = FakeDS(items)
    seed_all(0)
    idx = check_indices(get_subset_indices(ds, task="linear_classification_multi_label",
                                           strategy="stratified", label_fraction=0.1,
                                           logger=LOG), len(ds))
    assert abs(len(idx) - 50) <= 10
    assert any(items[i]["target"][2] > 0 for i in idx), "rare label dropped"
