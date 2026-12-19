# SPDX-License-Identifier: LGPL-3.0-or-later
"""MUSA AOTI export compatibility for the validated torch/Triton ABI."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import os
from pathlib import Path
import sys
from types import ModuleType

HOOKS = ("aoti_scratch_compat", "aoti_bmm_compat")
DIGESTS = {
    "aoti_scratch_compat": "28b751e9eed977b1a3bbe071c9d25961fd9541ac1764cadca51fb7ce90fa8f31",
    "aoti_bmm_compat": "4208c08558c8bae308204748095853b16557598ec5432c07a0f1c92b3a3c6d75",
}


def _load_adapter(name: str) -> ModuleType:
    """Load a hash-checked adapter discoverable on the normal Python path."""
    spec = importlib.util.find_spec(name)
    if spec is None or spec.origin is None:
        raise RuntimeError(f"Missing validated export adapter: {name}")
    path = Path(spec.origin)
    payload = path.read_bytes()
    if hashlib.sha256(payload).hexdigest() != DIGESTS[name]:
        raise RuntimeError(f"Unvalidated export adapter: {name}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        sys.modules.pop(name, None)
        raise
    return module


def install_codegen(mode: str = "both") -> None:
    """Install selected image adapters in this clean, export-only process."""
    if mode not in ("off", "scratch", "bmm", "both"):
        raise ValueError(mode)
    if os.environ.get("LD_PRELOAD") or any(hook in sys.modules for hook in HOOKS):
        raise RuntimeError("Start a clean export subprocess")

    import torch
    import torch_musa  # noqa: F401
    import triton

    if (torch.__version__.split("+")[0], triton.__version__.split("+")[0]) != (
        "2.9.0",
        "3.6.0",
    ):
        raise RuntimeError("Unvalidated torch/Triton ABI")
    if (
        torch._C._get_privateuse1_backend_name() != "musa"
        or not torch.musa.is_available()
    ):
        raise RuntimeError("Expected a MUSA device")
    for name, when in zip(HOOKS, ("scratch", "bmm")):
        if mode in ("both", when):
            _load_adapter(name)


def prepare(mode: str = "both") -> None:
    """Initialize the device runtime before installing export-time adapters."""
    from musa_runtime import install

    install(require_device=True)
    install_codegen(mode)


def main() -> None:
    """Run the native pt_expt freeze command with export-only adapters."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint")
    parser.add_argument("output")
    parser.add_argument("--mode", default="both", choices=("both", "scratch", "bmm", "off"))
    args = parser.parse_args()
    output = Path(args.output)
    if output.exists() or output.with_suffix(".pt2").exists():
        parser.error("Use a fresh artifact path")
    os.environ.setdefault("DP_DEVICE_PROVIDER", "musa")
    prepare(args.mode)
    from deepmd.main import main as deepmd_main

    deepmd_main(["--pt-expt", "freeze", "-c", args.checkpoint, "-o", args.output])


if __name__ == "__main__":
    main()
