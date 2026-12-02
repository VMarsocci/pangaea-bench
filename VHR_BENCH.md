# 🛰️ VHR-Bench: the PANGAEA very-high-resolution subset

> **Work in progress.** The VHR-Bench subset is being contributed to PANGAEA
> 2.0 in stages. The datasets and most encoders below are already in `main`;
> the remaining encoders, configuration fixes and the subset runner are being
> added in follow-up commits. Back to the [README](README.md).

VHR-Bench asks which pretraining regimes transfer best to very high resolution
(VHR) optical imagery. Every dataset has a ground sampling distance (GSD) of
1.5 m or finer. The suite has ten datasets in five task families, from
satellite and aerial platforms. It is the first of the PANGAEA 2.0 subsets that
focus on a specific question; others, for example hyperspectral or time series,
can follow the same pattern.

## Datasets

| Config | Task family | Platform | GSD |
|---|---|---|---|
| `spacenet2` | Semantic segmentation (buildings) | Satellite (WorldView-3) | 0.3 m |
| `spacenet3` | Semantic segmentation (roads) | Satellite (WorldView-3) | 0.3 m |
| `flair2` | Semantic segmentation (land cover) | Aerial | 0.2 m |
| `hot_buildings` | Semantic segmentation (buildings) | Mixed (OpenAerialMap) | 0.3–0.5 m |
| `xview2` | Change detection (building damage) | Satellite (Maxar) | < 0.8 m |
| `opencanopy` | Regression (canopy height) | Satellite (SPOT 6/7) | 1.5 m |
| `everwatch` | Object detection (birds) | Aerial | 0.1 m |
| `nzcattle_det` | Object detection (cattle) | Aerial | 0.1 m |
| `mpv4ger` | Classification (PV panels) | Aerial | 0.1 m |
| `pureforest` | Classification (tree species) | Aerial | 0.2 m |

`opencanopy` uses Open-Canopy-Small, a 10% subset of the Open-Canopy training
and validation splits with the full test split.

## Protocol

All encoders are evaluated with a frozen backbone, RGB input, and one fixed
decoder per task family:

| Task family | `task` | `decoder` | `preprocessing` | `criterion` | Metric |
|---|---|---|---|---|---|
| Segmentation | `segmentation` | `seg_upernet` | `seg_default` | `cross_entropy` | mIoU |
| Change detection | `change_detection` | `seg_siamupernet_conc` | `seg_default` | `cross_entropy` | mIoU |
| Regression | `regression` | `reg_upernet` | `seg_default` | `mse` | RMSE |
| Object detection | `object_detection` | `det_faster_rcnn` | `det_default` | `none` | mAP@50 |
| Classification | `linear_classification` | `cls_linear` | `cls_resize` | `cross_entropy` | macro F1 |

Decoders are trained for 80 epochs with batch size 8, on the full training set
and on a 10% stratified subset (`limited_label_train=0.1`,
`limited_label_strategy=stratified`), with seeds 42, 1234 and 2025.
For example:

```
torchrun --nnodes=1 --nproc_per_node=1 pangaea/run.py \
   --config-name=train \
   dataset=flair2 \
   encoder=dinov3_vitl16 \
   decoder=seg_upernet \
   preprocessing=seg_default \
   criterion=cross_entropy \
   task=segmentation \
   batch_size=8 \
   limited_label_train=0.1 \
   limited_label_strategy=stratified \
   seed=42
```

Per-dataset scores are combined into one aggregate: each metric is mapped to
its closeness to a perfect score (metric / 100, or 1 − (RMSE / r)² for
Open-Canopy-Small, where r is the standard deviation of the test targets), and
the ten scores are combined with a geometric mean, per seed, then averaged over
seeds.

## Status

- [x] The ten datasets, with auto-download (merged in PANGAEA 2.0)
- [x] Object-detection task and Faster R-CNN decoder (merged in PANGAEA 2.0)
- [x] Frozen encoders kept in eval mode during decoder training (#171)
- [ ] Encoder configuration fixes used in the VHR-Bench runs
- [ ] Remaining encoders evaluated in VHR-Bench
- [ ] Subset runner and aggregation script
- [ ] Reference results
