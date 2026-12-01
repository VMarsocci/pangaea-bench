"""Every config the PR ships (and every command the README advertises) must compose."""

import re

import pytest
from omegaconf import OmegaConf

from pangaea.conf.schema import PangaeaConfig
from tests.conftest import ALL_ENCODERS, REPO, compose_cfg

ALL_DATASETS = sorted(p.stem for p in (REPO / "configs" / "dataset").glob("*.yaml"))
# Known issues that predate the PR (identical config on main). Evaluators use
# len(classes) as num_classes, so this is worth fixing separately.
PRE_EXISTING: dict[str, str] = {}


def readme_commands() -> list[tuple[int, str, list[str]]]:
    """(line, config_name, overrides) for every `pangaea/run.py` command in README.md and SETUP.md."""
    text = "\n".join((REPO / f).read_text() for f in ("README.md", "SETUP.md"))
    joined = re.sub(r"\\\s*\n", " ", text)
    out = []
    for m in re.finditer(r"pangaea/run\.py([^\n`]*)", joined):
        tokens = m.group(1).split()
        if not tokens or tokens == ["..."]:
            continue
        line = joined.count("\n", 0, m.start()) + 1
        config_name = "train"
        overrides = []
        for t in tokens:
            if t.startswith("--config-name="):
                config_name = t.split("=", 1)[1]
            elif "=" in t and not t.startswith("-"):
                overrides.append(t)
        out.append((line, config_name, overrides))
    return out


READMES = readme_commands()


@pytest.fixture(autouse=True)
def _geobench_env(monkeypatch, tmp_path):
    # documented requirement for the GeoBench configs (README: export GEO_BENCH_DIR=...)
    monkeypatch.setenv("GEO_BENCH_DIR", str(tmp_path))


def test_readme_has_examples():
    assert len(READMES) >= 10


@pytest.mark.parametrize(
    "config_name,overrides",
    [(c, o) for _, c, o in READMES],
    ids=[f"L{l}-" + "-".join(v.split("=")[1] for v in o[:3]) for l, _, o in READMES],
)
def test_readme_command_composes(config_name, overrides):
    if config_name == "test":
        pytest.skip("test commands need an experiment dir; covered in test_cli.py")
    cfg = compose_cfg(overrides, config_name)
    OmegaConf.resolve(cfg)


@pytest.mark.parametrize("encoder", ALL_ENCODERS)
def test_encoder_config_resolves(encoder):
    cfg = compose_cfg(
        [
            "task=segmentation",
            "dataset=sen1floods11",
            f"encoder={encoder}",
            "decoder=seg_upernet",
            "preprocessing=seg_default",
            "criterion=cross_entropy",
        ]
    )
    OmegaConf.resolve(cfg)
    enc = cfg.encoder
    assert enc._target_
    assert isinstance(enc.input_size, int)
    assert len(enc.input_bands) >= 1


@pytest.mark.parametrize("dataset", ALL_DATASETS)
def test_dataset_config_resolves(dataset, request):
    if dataset in PRE_EXISTING:
        request.applymarker(pytest.mark.xfail(reason=PRE_EXISTING[dataset], strict=True))
    cfg = compose_cfg(
        [
            "task=segmentation",
            f"dataset={dataset}",
            "encoder=remoteclip",
            "decoder=seg_upernet",
            "preprocessing=seg_default",
            "criterion=cross_entropy",
        ]
    )
    ds = OmegaConf.to_container(cfg.dataset, resolve=True)
    # binary datasets use num_classes=1 with two class names (same convention as main)
    assert len(ds["classes"]) == ds["num_classes"] or (
        ds["num_classes"] == 1 and len(ds["classes"]) == 2
    ), "classes / num_classes mismatch"
    for mod, bands in ds["bands"].items():
        for stat in ("data_mean", "data_std", "data_min", "data_max"):
            assert len(ds[stat][mod]) == len(bands), f"{stat}[{mod}] length != bands"
    if ds.get("distribution") is not None:
        assert len(ds["distribution"]) == len(ds["classes"])


def test_schema_accepts_default_train_config():
    cfg = compose_cfg(
        [
            "task=segmentation",
            "dataset=sen1floods11",
            "encoder=remoteclip",
            "decoder=seg_upernet",
            "preprocessing=seg_default",
            "criterion=cross_entropy",
        ]
    )
    schema = OmegaConf.structured(PangaeaConfig)
    OmegaConf.merge(schema, OmegaConf.masked_copy(cfg, [k for k in schema if k in cfg]))


def test_schema_rejects_wrong_type():
    schema = OmegaConf.structured(PangaeaConfig)
    with pytest.raises(Exception):
        OmegaConf.merge(schema, OmegaConf.create({"batch_size": "eight"}))


def test_schema_covers_train_and_test_yaml_keys():
    """Every scalar top-level key of train.yaml/test.yaml is validated by the schema,
    and the schema has no keys that neither file defines."""
    schema = OmegaConf.structured(PangaeaConfig)
    yaml_keys = set()
    for name in ("train", "test"):
        y = OmegaConf.load(REPO / "configs" / f"{name}.yaml")
        yaml_keys |= {k for k in y if k != "defaults"}
    assert yaml_keys - set(schema) == set(), "keys missing from schema"
    assert set(schema) - yaml_keys == set(), "schema keys no yaml defines"
