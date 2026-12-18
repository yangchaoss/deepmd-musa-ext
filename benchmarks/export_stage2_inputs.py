#!/usr/bin/env python3
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Pack a fixed-atom DeePMD system into the Stage 2 CSR benchmark format."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from deepmd_musa_ext.nano.frame_store import build_periodic_csr


def export_system(system: Path, output: Path, *, natoms: int, frames: int, cutoff: float) -> dict:
    system = system.resolve()
    type_file = system / "type.raw"
    if not type_file.is_file():
        raise FileNotFoundError(type_file)
    atype = np.loadtxt(type_file, dtype=np.int32, ndmin=1).reshape(-1)
    if atype.shape != (natoms,) or np.any(atype < 0):
        raise ValueError(f"{type_file}: expected {natoms} nonnegative atom type indices")
    if cutoff <= 0 or not np.isfinite(cutoff):
        raise ValueError("cutoff must be finite and positive")

    collected = {key: [] for key in ("coord", "cell", "energy", "force")}
    for set_path in sorted(path for path in system.glob("set.*") if path.is_dir()):
        arrays = {}
        for name in collected:
            file = set_path / f"{name if name != 'cell' else 'box'}.npy"
            if name == "cell" and not file.is_file():
                file = set_path / "cell.npy"
            if not file.is_file():
                raise FileNotFoundError(file)
            arrays[name] = np.load(file, allow_pickle=False)
        count = len(arrays["coord"])
        if any(len(value) != count for value in arrays.values()):
            raise ValueError(f"{set_path}: frame counts differ across label arrays")
        for index in range(count):
            collected["coord"].append(np.asarray(arrays["coord"][index]).reshape(natoms, 3))
            collected["cell"].append(np.asarray(arrays["cell"][index]).reshape(3, 3))
            collected["energy"].append(np.asarray(arrays["energy"][index]).reshape(1))
            collected["force"].append(np.asarray(arrays["force"][index]).reshape(natoms, 3))
            if len(collected["coord"]) == frames:
                break
        if len(collected["coord"]) == frames:
            break
    if len(collected["coord"]) != frames:
        raise ValueError(f"{system}: found {len(collected['coord'])} frames; need {frames}")

    coord = np.asarray(collected["coord"])
    cell = np.asarray(collected["cell"])
    energy = np.asarray(collected["energy"])
    force = np.asarray(collected["force"])
    atype_frames = np.broadcast_to(atype, (frames, natoms)).copy()
    csr = [build_periodic_csr(coord[index], cell[index], cutoff) for index in range(frames)]
    edge_offsets = np.zeros(frames + 1, dtype=np.int64)
    for index, frame in enumerate(csr):
        edge_offsets[index + 1] = edge_offsets[index] + len(frame.col_idx)
    row_ptr = np.stack([np.asarray(frame.row_ptr, dtype=np.int64) for frame in csr])
    col_idx = np.concatenate([np.asarray(frame.col_idx, dtype=np.int32) for frame in csr])
    shift = np.concatenate([np.asarray(frame.shift, dtype=np.int32) for frame in csr], axis=0)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output,
        atype=atype_frames,
        coord=coord,
        cell=cell,
        energy=energy,
        force=force,
        row_ptr=row_ptr,
        edge_offsets=edge_offsets,
        col_idx=col_idx,
        shift=shift,
    )
    return {
        "system": str(system),
        "output": str(output),
        "frames": frames,
        "natoms_per_frame": natoms,
        "atoms": frames * natoms,
        "valid_edges": int(edge_offsets[-1]),
        "cutoff": float(cutoff),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--system", type=Path, required=True, help="one DeePMD system with type.raw and set.*")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--natoms", type=int, choices=(72, 108), required=True)
    parser.add_argument("--frames", type=int, choices=(10, 15), required=True)
    parser.add_argument("--cutoff", type=float, required=True, help="must match model.get_rcut()")
    args = parser.parse_args(argv)
    expected_frames = 10 if args.natoms == 108 else 15
    if args.frames != expected_frames:
        parser.error(f"auto:1024 requires {expected_frames} frames for {args.natoms} atoms")
    try:
        receipt = export_system(args.system, args.output, natoms=args.natoms, frames=args.frames, cutoff=args.cutoff)
    except Exception as exc:
        print(f"Stage 2 input export blocked: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    print("STAGE2_INPUT", receipt)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
