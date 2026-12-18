# SPDX-License-Identifier: LGPL-3.0-or-later
"""Prepare and verify the separately supplied, tested MP31 runtime assets."""

from __future__ import annotations

import argparse
import hashlib
import os
from importlib import metadata
from pathlib import Path
from types import ModuleType

BINDING = "9321cc519649c64c2146e2157046d2e8d22cd2fc9a5b67de56188b3d709d1f76"
ABI = "e69ebf35184bbc60a30876ec6473c2bc1dd5d3d03389512750fe395124cc6519"
BINARY = {
    "dpa4c_train_kernels.mubin": "7c01dcd0f8f221e98d1f91ae633cf212624eb9401aec72310ea2389096b5f77d",
    "libdpa4c_train.so": "62327f512ae105cb589b98e7e1c5519ec700fffa957637cea19ec34466b1f4c8",
    "libstage1.so": "c4c890173eba2384f9d0754db8469d0a6a48a150432045f8e3de08d61c309ff3",
    "schedule.mubin": "5b82d05bc134ff4ca4e179661a2afeb54695b8d649905c421176db9f99b3f066",
}
RECIPE = {
    "libdpa4c_train.so": "f11f5b2dab7aa8bd5b0d71f085f2ee1b55295b535d10714adaeded126d11171c",
    "recipe.mubin": "326688f155360564ce739f03c5c28f139295ef8bfa1f23427f1cd60553325782",
}
GRADIENT = {
    "gradient/libdpa4c_train.so": "a6af3f4a40d5f2d7fd283fedc0f9cef32254cd19f220f715c5390a09e91da501",
    "gradient/dpa4c_train_kernels.mubin": BINARY["dpa4c_train_kernels.mubin"],
}
RUNTIME = "deepmd_musa_nano_mp31"
_loaded: ModuleType | None = None


def runtime_root() -> Path | None:
    """Prefer the explicit path, even if invalid, over an installed companion."""
    if "DP_NANO_KIT" in os.environ:
        value = os.environ["DP_NANO_KIT"]
        return Path(value) if value else None
    try:
        dist = metadata.distribution(RUNTIME)
    except metadata.PackageNotFoundError:
        return None
    return Path(dist.locate_file("_" + RUNTIME)).resolve()


def drivers(
    root: Path, *, recipe: bool = False, gradient: bool = False
) -> dict[str, str]:
    """Return the exact allowlist for this binding, driver and requested features."""
    expected = dict(BINARY)
    if (root / "build" / "recipe.mubin").exists():
        expected.update(RECIPE)
    elif recipe:
        raise FileNotFoundError("missing clipping/EMA runtime")
    if gradient:
        expected.update(GRADIENT)
    return expected


def checked(path: Path, digest: str) -> bytes:
    """Read a trusted artifact without following an input-file import path."""
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"unexpected MP31 artifact: {path.name}")
    return data


def prepare(
    kit: Path,
    stage1: Path,
    dest: Path,
    recipe: Path | None = None,
    gradient: Path | None = None,
) -> None:
    """Copy verified binaries and remove the legacy process-wide policy installer."""
    source = checked(kit / "abi.py", BINDING)
    data = (
        source[: source.index(b"try:\n    from musa_runtime")]
        + source[source.index(b"from deepmd.dpmodel.train.timing") :]
    )
    if hashlib.sha256(data).hexdigest() != ABI:
        raise ValueError("unexpected binding version")
    files = {name: kit / "build" / name for name in BINARY}
    for name in ("libstage1.so", "schedule.mubin"):
        files[name] = stage1 / name
    expected = dict(BINARY)
    if recipe is not None:
        expected.update(RECIPE)
        files.update({name: recipe / name for name in RECIPE})
    if gradient is not None:
        expected.update(GRADIENT)
        files.update({name: gradient / "build" / name for name in GRADIENT})
    verified = {name: checked(path, expected[name]) for name, path in files.items()}
    dest.mkdir(mode=0o700, parents=True, exist_ok=False)
    (dest / "build").mkdir()
    (dest / "abi.py").write_bytes(data)
    if gradient is not None:
        (dest / "build/gradient").mkdir()
    for name, payload in verified.items():
        (dest / "build" / name).write_bytes(payload)


def load_abi(*, recipe: bool = False, gradient: bool = False) -> ModuleType:
    """Verify the pinned ABI and drivers before importing any kit code."""
    global _loaded
    root = runtime_root()
    if root is None:
        raise FileNotFoundError("install the MP31 runtime or set DP_NANO_KIT")
    if not root.is_absolute():
        raise ValueError("DP_NANO_KIT must be an absolute directory")
    path = root.resolve() / "abi.py"
    if _loaded is not None and _loaded.__file__ != str(path):
        raise RuntimeError("changing MP31 kits requires a fresh process")
    data = checked(path, ABI)
    expected = drivers(path.parent, recipe=recipe, gradient=gradient)
    for name, digest in expected.items():
        checked(path.parent / "build" / name, digest)
    if _loaded is None:
        # Compile the bytes just checked. Never put the asset directory on sys.path.
        module = ModuleType("_deepmd_nano_bindings")
        module.__file__ = str(path)
        exec(compile(data, str(path), "exec"), module.__dict__)  # noqa: S102
        _loaded = module
    return _loaded


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("kit", "stage1", "dest"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--recipe", type=Path)
    parser.add_argument("--gradient", type=Path)
    prepare(**vars(parser.parse_args()))
