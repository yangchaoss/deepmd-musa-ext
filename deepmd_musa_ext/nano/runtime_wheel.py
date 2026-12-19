# SPDX-License-Identifier: LGPL-3.0-or-later
"""Pack a verified MP31 asset directory locally without importing its binding."""

from __future__ import annotations

import argparse
import base64
import hashlib
import io
import os
import zipfile
from pathlib import Path

from .assets import ABI, RUNTIME, checked, drivers

TAG = "py3-none-linux_x86_64"


def build(root: Path, dest: Path) -> Path:
    """Create a private, reproducible companion wheel from allowlisted files only."""
    lib = root / "build"
    files = {"abi.py": checked(root / "abi.py", ABI)}
    for name, digest in drivers(root, gradient=(lib / "gradient").exists()).items():
        files["build/" + name] = checked(lib / name, digest)
    # A different combination of optional drivers must have a distinct wheel.
    identity = hashlib.sha256()
    for name, payload in sorted(files.items()):
        identity.update(name.encode() + b"\0" + hashlib.sha256(payload).digest())
    version = "0.1.0+" + identity.hexdigest()[:16]
    stem = f"{RUNTIME}-{version}"
    info = stem + ".dist-info"
    entries = {f"_{RUNTIME}/{name}": data for name, data in files.items()}
    entries[info + "/METADATA"] = (
        f"Metadata-Version: 2.1\nName: {RUNTIME.replace('_', '-')}\nVersion: {version}\n"
        "Requires-Python: >=3.9\nSummary: Private MUSA MP31 Nano runtime\n\n"
    ).encode()
    entries[info + "/WHEEL"] = (
        f"Wheel-Version: 1.0\nGenerator: deepmd-musa-ext\nRoot-Is-Purelib: false\nTag: {TAG}\n"
    ).encode()
    record = info + "/RECORD"
    rows = []
    for path, data in sorted(entries.items()):
        digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=")
        rows.append(f"{path},sha256={digest.decode()},{len(data)}\n")
    entries[record] = ("".join(rows) + record + ",,\n").encode()
    archive = io.BytesIO()
    with zipfile.ZipFile(archive, "w") as wheel:
        for path, data in entries.items():
            wheel.writestr(
                zipfile.ZipInfo(path), data, compress_type=zipfile.ZIP_DEFLATED
            )
    dest.mkdir(parents=True, exist_ok=True, mode=0o700)
    target = dest / f"{stem}-{TAG}.whl"
    with open(target, "xb", opener=lambda p, flags: os.open(p, flags, 0o600)) as out:
        out.write(archive.getbuffer())
    return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Directory prepared by nano.assets")
    parser.add_argument("dest", type=Path, help="Private output directory")
    print(build(**vars(parser.parse_args())))
