# SPDX-License-Identifier: LGPL-3.0-or-later
"""Opt-in single-device regression and timings on a real checkpoint and frames."""

import argparse
import json
import time
from pathlib import Path

import numpy as np


def frames(dp, systems, limit):
    rows = []
    for system in systems:
        species = (system / "type_map.raw").read_text().split()
        ids = np.loadtxt(system / "type.raw", dtype=int, ndmin=1)
        types = np.array([dp.get_type_map().index(species[i]) for i in ids])
        for folder in sorted(system.glob("set.*")):
            coords = np.load(folder / "coord.npy", mmap_mode="r")
            boxes = np.load(folder / "box.npy", mmap_mode="r")
            for c, b in zip(coords[:limit], boxes[:limit], strict=True):
                rows.append(
                    (
                        c.astype(np.float32).reshape(1, -1),
                        b.astype(np.float32).reshape(1, 9),
                        types,
                    )
                )
    if len(rows) < 2 or np.array_equal(rows[0][0], rows[1][0]):
        raise ValueError("provide at least two distinct frames")
    return rows


def evaluate(dp, rows, atomic=True):
    start = time.perf_counter()
    outputs = [dp.eval(*row, atomic=atomic) for row in rows]
    return outputs, time.perf_counter() - start


def errors(ref, got, atomic=True):
    keys = ("energy", "force", "virial", "atom_energy", "atom_virial")[
        : 5 if atomic else 3
    ]
    result = dict.fromkeys(keys, 0.0)
    for x, y in zip(ref, got, strict=True):
        for k, a, b in zip(keys, x, y, strict=True):
            assert (
                a.shape == b.shape
                and a.dtype == b.dtype
                and np.isfinite(a).all()
                and np.isfinite(b).all()
            )
            result[k] = max(result[k], float(np.max(np.abs(a - b))))
    assert max(result.values()) < 1.0e-3, result
    return result


def check(args):
    import musa_compat
    import torch_musa  # noqa: F401

    for key in (
        "install_geometry_matmul",
        "install_fp64_argsort",
        "install_fp64_where",
        "install_fp64_sqrt",
    ):
        getattr(musa_compat, key)()
    from deepmd.infer import DeepPot
    from deepmd.pt_expt.infer.checkpoint_context import checkpoint_context
    from deepmd_musa_replay.compat import enable_image_fp64

    from deepmd_musa_ext.packed import PackedReplay

    dp = DeepPot(
        str(args.model.resolve()), neighbor_graph_method="dense", auto_batch_size=False
    )
    m = dp.deep_eval._dpmodel.eval().requires_grad_(False)
    device = m.atomic_model.descriptor.stddev.device
    enable_image_fp64()
    rows = frames(dp, args.system, args.limit)
    evaluate(dp, rows[:1])
    ref, native = evaluate(dp, rows)
    public, _ = evaluate(dp, rows, False)
    p = PackedReplay(device, buckets=(1,))
    with checkpoint_context(dp, p) as refused:
        fallback = errors(ref[:1], evaluate(dp, rows[:1])[0])
    assert (
        refused == {"refused": 1}
        and p.count["overflow"] == 1
        and not p.engine.count["replays"]
    )
    p = PackedReplay(device, buckets=tuple(args.buckets), min_uses=2)
    with checkpoint_context(dp, p) as stats:
        deferred = errors(ref[:1], evaluate(dp, rows[:1])[0])
        assert stats == {"refused": 1} and p.count["deferred"] == 1
        first, cold = evaluate(dp, rows)
        initial = errors(ref, first)
        assert p.engine.count["captures"] >= 1
        warm = []
        before = stats["served"]
        for _ in range(3):
            out, seconds = evaluate(dp, rows[::-1])
            warm.append(seconds)
            errors(ref[::-1], out)
        basic = errors(public, evaluate(dp, rows, False)[0], False)
        assert stats["served"] - before == 4 * len(rows)
        assert stats["served"] == p.engine.count["replays"]
        assert initial == errors(ref, first)
        m.load_state_dict(m.state_dict())
        stale = errors(ref[:1], evaluate(dp, rows[:1])[0])
        assert stats["bypass"] == 1
        graphs = dict(p.engine.count)
    assert p.engine.pool.stats()["external_bytes"] == 0 and p.owner is None
    return {
        "frames": len(rows),
        "atoms": sum(t.size for _, _, t in rows),
        "buckets": args.buckets,
        "native_s": native,
        "first_s": cold,
        "warm_s": warm,
        "served": dict(stats),
        "graphs": graphs,
        "shapes": dict(p.count),
        "max_abs": initial,
        "non_atomic": basic,
        "fallback": fallback,
        "deferred": deferred,
        "stale": stale,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("system", nargs="+", type=Path)
    parser.add_argument("--limit", type=int, default=4)
    parser.add_argument("--buckets", type=int, nargs="+", default=(6144, 10240, 16384))
    print(json.dumps(check(parser.parse_args()), allow_nan=False))
