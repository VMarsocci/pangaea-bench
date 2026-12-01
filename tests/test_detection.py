"""Object detection: bbox-aware preprocessing, collate, mAP evaluation, sliding windows."""

import pytest
import torch
from torch.utils.data import DataLoader

from pangaea.engine.data_preprocessor import DetResize, DetSpatialAugment
from pangaea.engine.det_evaluator import DetEvaluator
from pangaea.utils.collate_fn import get_det_collate_fn


def det_sample(H=512, W=512, boxes=None, labels=None):
    boxes = torch.tensor(boxes if boxes is not None else [[10, 20, 50, 60]], dtype=torch.float32)
    labels = torch.tensor(labels if labels is not None else [1] * len(boxes), dtype=torch.int64)
    return {
        "image": {"optical": torch.randn(3, 1, H, W)},
        "boxes": boxes.reshape(-1, 4),
        "labels": labels,
        "metadata": {},
    }


# ------------------------------------------------------------- preprocessing


def test_det_hflip_mirrors_boxes():
    aug = DetSpatialAugment(hflip_prob=1.0, vflip_prob=0.0, crop=False, encoder_input_size=224)
    s = det_sample(W=100, H=80, boxes=[[10, 20, 30, 40]])
    out = aug(s)
    torch.testing.assert_close(out["boxes"], torch.tensor([[70.0, 20.0, 90.0, 40.0]]))
    assert out["image"]["optical"].shape == (3, 1, 80, 100)


def test_det_vflip_mirrors_boxes():
    aug = DetSpatialAugment(hflip_prob=0.0, vflip_prob=1.0, crop=False, encoder_input_size=224)
    out = aug(det_sample(W=100, H=80, boxes=[[10, 20, 30, 40]]))
    torch.testing.assert_close(out["boxes"], torch.tensor([[10.0, 40.0, 30.0, 60.0]]))


def test_det_flip_moves_image_and_boxes_together():
    """The pixels inside the box must follow the box."""
    aug = DetSpatialAugment(hflip_prob=1.0, vflip_prob=1.0, crop=False, encoder_input_size=64)
    s = det_sample(H=64, W=64, boxes=[[5, 10, 15, 20]])
    s["image"]["optical"].zero_()
    s["image"]["optical"][:, :, 10:20, 5:15] = 1.0
    out = aug(s)
    x0, y0, x1, y1 = out["boxes"][0].round().long().tolist()
    img = out["image"]["optical"][0, 0]
    assert img[y0:y1, x0:x1].mean() == 1.0 and img.sum() == 100


@pytest.mark.parametrize("seed", range(5))
def test_det_random_crop_keeps_boxes_inside_and_labels_aligned(seed):
    torch.manual_seed(seed)
    aug = DetSpatialAugment(hflip_prob=0.5, vflip_prob=0.5, crop=True, encoder_input_size=224)
    boxes = [[0, 0, 30, 30], [200, 200, 260, 260], [480, 480, 511, 511], [100, 300, 140, 340]]
    out = aug(det_sample(boxes=boxes, labels=[1, 2, 3, 4]))
    assert out["image"]["optical"].shape == (3, 1, 224, 224)
    b = out["boxes"]
    assert b.shape[0] == out["labels"].shape[0]
    if len(b):
        assert (b >= 0).all() and (b <= 224).all()
        assert (b[:, 2] > b[:, 0]).all() and (b[:, 3] > b[:, 1]).all()


def test_det_crop_pads_small_images():
    aug = DetSpatialAugment(hflip_prob=0, vflip_prob=0, crop=True, encoder_input_size=224)
    out = aug(det_sample(H=100, W=150, boxes=[[10, 10, 40, 40]]))
    assert out["image"]["optical"].shape == (3, 1, 224, 224)
    assert out["boxes"].shape == (1, 4)


def test_det_resize_scales_boxes():
    out = DetResize(encoder_input_size=256)(det_sample(H=512, W=1024, boxes=[[100, 100, 200, 300]]))
    assert out["image"]["optical"].shape == (3, 1, 256, 256)
    torch.testing.assert_close(out["boxes"], torch.tensor([[25.0, 50.0, 50.0, 150.0]]))


def test_det_preprocessing_handles_empty_images():
    aug = DetSpatialAugment(hflip_prob=1.0, vflip_prob=1.0, crop=True, encoder_input_size=224)
    out = aug(det_sample(boxes=torch.zeros(0, 4).tolist(), labels=[]))
    assert out["boxes"].shape == (0, 4) and out["labels"].shape == (0,)


def test_det_collate_variable_box_counts():
    batch = [det_sample(boxes=[[0, 0, 5, 5]] * k, labels=[1] * k) for k in (0, 1, 3)]
    out = get_det_collate_fn(["optical"])(batch)
    assert out["image"]["optical"].shape == (3, 3, 1, 512, 512)
    assert [len(b) for b in out["boxes"]] == [0, 1, 3]
    assert [len(l) for l in out["labels"]] == [0, 1, 3]


# ---------------------------------------------------------------- evaluator


class DetDS(torch.utils.data.Dataset):
    classes = ["Background", "Cattle", "Dog"]
    ignore_index = -1
    split = "test"
    dataset_name = "FakeDet"

    def __init__(self, samples):
        self.samples = samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        return self.samples[i]


class _Enc:
    def __init__(self, s):
        self.input_size = s


class _Holder:
    def __init__(self, m):
        self.encoder = m.encoder
        self._m = m

    def load_state_dict(self, *a, **k):
        pass


class OracleDet(torch.nn.Module):
    """Returns the ground-truth boxes that fall inside each tile, in tile coordinates.

    Ground truth is passed through a lookup keyed by the image's channel-0 mean, which
    survives tiling because every pixel of image i carries value i.
    """

    def __init__(self, gts, input_size, jitter=0.0):
        super().__init__()
        self.gts = gts
        self.encoder = _Enc(input_size)
        self.jitter = jitter
        self._holder = _Holder(self)

    @property
    def module(self):  # mimics DDP: evaluators read model.module.encoder.input_size
        return self._holder

    def forward(self, img):
        x = next(iter(img.values()))
        out = []
        for tile in x:
            gid = int(round(float(tile[1].mean())))
            ox, oy = float(tile[2, 0, 0, 0]), float(tile[3, 0, 0, 0])
            b, l = self.gts[gid]
            s = self.encoder.input_size
            tb = b - torch.tensor([ox, oy, ox, oy])
            inside = (tb[:, 0] >= 0) & (tb[:, 1] >= 0) & (tb[:, 2] <= s) & (tb[:, 3] <= s)
            out.append({"boxes": tb[inside] + self.jitter, "labels": l[inside],
                        "scores": torch.ones(int(inside.sum()))})
        return out


def det_eval_samples(H, W):
    """Channel 1 = sample id, channels 2/3 = absolute x/y (so tiles know their origin)."""
    gts, samples = [], []
    for i, boxes in enumerate([[[10, 10, 40, 40], [300, 100, 340, 150]],
                               [[150, 150, 200, 190]], []]):
        b = torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4)
        l = torch.tensor([1 + (k % 2) for k in range(len(b))], dtype=torch.int64)
        img = torch.zeros(4, 1, H, W)
        img[1] = i
        img[2] = torch.arange(W).float().view(1, 1, W)
        img[3] = torch.arange(H).float().view(1, H, 1)
        samples.append({"image": {"optical": img}, "boxes": b, "labels": l, "metadata": {}})
        gts.append((b, l))
    return samples, gts


@pytest.mark.parametrize("mode", ["sliding", "whole"])
def test_det_evaluator_perfect_predictions_give_map_1(dist_env, tmp_path, mode):
    H = W = 448 if mode == "sliding" else 224
    samples, gts = det_eval_samples(448, 448)
    if mode == "whole":
        samples = [s for s in samples]  # same samples; model sees the full image
    loader = DataLoader(DetDS(samples), batch_size=2, collate_fn=get_det_collate_fn(["optical"]))
    ev = DetEvaluator(loader, tmp_path, torch.device("cpu"), inference_mode=mode,
                      sliding_inference_batch=3)
    model = OracleDet(gts, 224 if mode == "sliding" else 448)
    metrics, _ = ev.evaluate(model, "m")
    assert metrics["map_50"] == pytest.approx(1.0)
    assert metrics["map"] == pytest.approx(1.0)


def test_det_evaluator_shifted_boxes_lower_map(dist_env, tmp_path):
    samples, gts = det_eval_samples(448, 448)
    loader = DataLoader(DetDS(samples), batch_size=1, collate_fn=get_det_collate_fn(["optical"]))
    ev = DetEvaluator(loader, tmp_path, torch.device("cpu"), inference_mode="sliding")
    metrics, _ = ev.evaluate(OracleDet(gts, 224, jitter=25.0), "m")
    assert metrics["map"] < 0.5


def test_det_sliding_image_smaller_than_window(dist_env, tmp_path):
    """det_default.test has no resize/crop, so a native tile smaller than
    encoder.input_size (e.g. HOT buildings 256px with a larger encoder) reaches
    sliding_detect. Guard: the single window must start at 0, boxes unshifted."""
    H = 160
    samples, gts = [], []
    for i, boxes in enumerate([[[10, 10, 40, 40]], [[100, 90, 150, 140]]]):
        b = torch.tensor(boxes, dtype=torch.float32)
        l = torch.ones(len(b), dtype=torch.int64)
        img = torch.zeros(4, 1, H, H)
        img[1] = i
        img[2] = torch.arange(H).float().view(1, 1, H)
        img[3] = torch.arange(H).float().view(1, H, 1)
        samples.append({"image": {"optical": img}, "boxes": b, "labels": l, "metadata": {}})
        gts.append((b, l))
    loader = DataLoader(DetDS(samples), batch_size=1, collate_fn=get_det_collate_fn(["optical"]))
    ev = DetEvaluator(loader, tmp_path, torch.device("cpu"), inference_mode="sliding")
    metrics, _ = ev.evaluate(OracleDet(gts, 224), "m")
    assert metrics["map"] == pytest.approx(1.0)
