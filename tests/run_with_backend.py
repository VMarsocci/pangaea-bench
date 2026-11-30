"""Launch pangaea/run.py, optionally forcing the torch.distributed backend.

run.py hardcodes backend="nccl". On machines where NCCL cannot initialise (e.g. some
vGPUs: "Cuda failure 'operation not supported'"), set PANGAEA_TEST_DIST_BACKEND=gloo
and the CLI tests will launch through this shim. Everything else is the real run.py.
"""

import os
import runpy
import sys

import torch.distributed as dist

backend = os.environ.get("PANGAEA_TEST_DIST_BACKEND")
if backend:
    _orig = dist.init_process_group

    def _init(*args, **kwargs):
        kwargs["backend"] = backend
        args = args[1:] if args else args
        return _orig(*args, **kwargs)

    dist.init_process_group = _init

run_py = sys.argv[1]
sys.argv = [run_py, *sys.argv[2:]]
runpy.run_path(run_py, run_name="__main__")
