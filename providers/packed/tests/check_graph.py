# SPDX-License-Identifier: LGPL-3.0-or-later
"""Run the installed provider on real MUSA graphs with a diagnostic tensor lower."""

import json

import torch
import torch_musa  # noqa: F401
from deepmd_musa_replay.compat import enable_image_fp64

from deepmd_musa_ext.packed import PackedReplay


def reference(index, mask, n):
    key = torch.where(mask, index, n)
    order = torch.argsort(key, stable=True)
    return order, torch.searchsorted(key[order], torch.arange(n + 1))


def sample(n, edges, seed):
    gen = torch.Generator().manual_seed(seed)
    idx = torch.randint(n, (2, edges), generator=gen)
    mask = torch.rand(edges, generator=gen) > 0.2
    vec = torch.randn((edges, 3), generator=gen)
    atoms = torch.arange(n) + seed
    total = torch.tensor([n])
    args = (
        atoms,
        total,
        total.clone(),
        idx,
        vec,
        mask,
        *reference(idx[1], mask, n),
        *reference(idx[0], mask, n),
    )
    return tuple(x.to("musa:0") for x in args)


def lower(a, n, local, idx, r, mask, dest, dp, source, sp):
    return dict(
        zip(
            ("a", "n", "local", "idx", "vec", "mask", "dest", "dp", "source", "sp"),
            (a, n, local, idx, r * 2.0 + 1.0, mask, dest, dp, source, sp),
            strict=True,
        )
    )


def expected(inputs, cap):
    a, n, local, idx, r, mask = tuple(t.cpu() for t in inputs[:6])
    pad = cap - len(mask)
    idx = torch.nn.functional.pad(idx, (0, pad))
    r = torch.nn.functional.pad(r, (0, 0, 0, pad), value=1.0)
    mask = torch.nn.functional.pad(mask, (0, pad))
    return lower(
        a,
        n,
        local,
        idx,
        r,
        mask,
        *reference(idx[1], mask, len(a)),
        *reference(idx[0], mask, len(a)),
    )


@torch.no_grad()
def run():
    enable_image_fp64()
    p = PackedReplay(torch.device("musa:0"), buckets=(32, 64), min_uses=2)
    assert p.run(lower, *sample(8, 65, 1)) is None
    assert p.run(lower, *sample(8, 11, 2)) is None
    assert p.run(lower, *sample(8, 63, 3)) is None
    held = []
    try:
        for seed, e in enumerate((32, 1, 31, 58, 64, 17, 52, 4)):
            args = sample(8, e, seed)
            got = p.run(lower, *args)
            assert got is not None
            held.append((got, expected(args, 32 if e <= 32 else 64)))
        for outputs, reference_values in held:
            assert outputs.keys() == reference_values.keys()
            for name, val in outputs.items():
                assert torch.equal(val.cpu(), reference_values[name]), name
        assert p.engine.count == {"captures": 2, "replays": 8}
        assert p.count["deferred"] == 2 and p.count["overflow"] == 1
        stats = {
            "packed": dict(p.count),
            "graph": dict(p.engine.count),
            "exact_tensors": len(held) * 10,
        }
    finally:
        p.clear()
    stats["reserved_after_clear"] = p.engine.pool.stats()["external_bytes"]
    assert not stats["reserved_after_clear"] and p.owner is None
    print(json.dumps(stats, allow_nan=False))


if __name__ == "__main__":
    run()
