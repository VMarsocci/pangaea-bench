"""Pinned, non-interactive torch.hub loading."""

import sys

import torch


def load_pinned_hub_model(repo: str, ref: str, entrypoint: str, **kwargs):
    """torch.hub.load("<repo>:<ref>", ...) for a pinned commit.

    - trust_repo=True: without it torch >= 2.x prompts on stdin and non-interactive jobs
      (SLURM, nohup) die with "Exception: Untrusted repository.".
    - pinned `ref`: the code that builds the model is reproducible.
    - several hub repos (AnySat, MMEarth) ship a top-level `models` package; drop any cached
      one so the second repo loaded in a process does not import the first one's modules.
    """
    for name in [m for m in sys.modules if m == "models" or m.startswith("models.")]:
        del sys.modules[name]
    return torch.hub.load(
        f"{repo}:{ref}", entrypoint, trust_repo=True, skip_validation=True, **kwargs
    )
