# PANGAEA test suite

No dataset downloads are needed. Real dataset configs drive synthetic samples (`tests/synthetic.py`) through
the real preprocessors, models, evaluators and `pangaea/run.py`.

| File | What it checks | Needs | Time |
|---|---|---|---|
| `test_configs.py` | every README command, encoder and dataset config composes and resolves; schema | CPU | ~10 s |
| `test_engine.py` | sliding-window stitching, seg/reg metrics vs. independent numpy, visualizer, band filter/padding/normalization | CPU | ~10 s |
| `test_detection.py` | bbox-aware flip/crop/resize, detection collate, mAP (perfect = 1), sliding detection offsets | CPU | ~5 s |
| `test_ai4smallfarms.py` | AI4SmallFarms download with missing files (mocked server), image/mask pairing by name | CPU | ~5 s |
| `test_subset_sampler.py` | `limited_label_*` subsets: size, no duplicates, seed-reproducible, class ratios | CPU | ~5 s |
| `test_models.py` | all 50 encoders: feature contract, UPerNet train step, 512px sliding eval; every README pipeline forward + loss | CPU or GPU | ~6 min on GPU |
| `test_cli.py` | real `torchrun pangaea/run.py`: train → ckpt → test, test-only mode, cross-testing, predictions, limited labels, wandb offline, reg/cls/knn/det, main-era checkpoint compatibility | 1 GPU | ~3 min |

```bash
uv run pytest tests -m "not slow"                  # fast unit tests, CI-friendly
uv run pytest tests                                # everything (skips GPU tests without CUDA)
uv run pytest tests -m weights                     # opt-in: download every checkpoint, check nothing loads randomly
```

Environment knobs:

- `PANGAEA_TEST_DIST_BACKEND=gloo`: use this where NCCL can't initialise (some vGPUs). The CLI tests then launch
  `run.py` through `tests/run_with_backend.py`.
- `PANGAEA_TEST_DEVICE=cpu`: run the model tests on CPU. A single CUDA device-side assert poisons every test that
  follows it, so this isolates failures.
- `PANGAEA_MAIN_WORKTREE=/path/to/main/checkout`: enables the backward-compatibility test (train with `main`,
  evaluate with this branch).

`xfail` marks known issues and records the reason in each marker. Tests marked "same on main" cover issues that
predate this branch.
