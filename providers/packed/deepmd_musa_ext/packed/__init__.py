# SPDX-License-Identifier: LGPL-3.0-or-later
"""Preserve the public eager CSR graph ABI through a bounded replay engine."""

from collections import Counter

import torch
from deepmd_musa_replay.engine import ShapeBucketGraphEngine


def pack(local, dest, dp, source, sp, cap):
    """Append masked slots to each sorted order, leaving valid row offsets intact."""
    tail = torch.arange(len(dest), cap, device=local.device, dtype=local.dtype)
    return torch.cat([local, dp, sp, dest, tail, source, tail])


def unpack(packed, n, cap):
    return packed.split((1, n + 1, n + 1, cap, cap))


class PackedReplay:
    def __init__(self, device, *, buckets=(6144, 10240, 16384), limit=640, min_uses=1):
        self.device = torch.device(device)
        if self.device.type != "musa" or self.device.index is None or min_uses < 1:
            raise ValueError(
                "requires an indexed MUSA device and a positive admission count"
            )
        self.engine = ShapeBucketGraphEngine(
            self.device,
            {"cache_budget_bytes": 768 << 20},
            buckets=buckets,
            slots=4,
            graph_bytes=128 << 20,
        )
        self.limit = limit
        self.min_uses = min_uses
        self.count = Counter()
        self.visits = Counter()
        self.invoke = None
        self.owner = None

    def clear(self):
        self.engine.clear()
        self.invoke = None
        self.owner = None
        self.visits.clear()

    def run(self, fn, a, n, local, idx, vec, mask, dest, dp, source, sp):
        if self.owner is not None and self.owner is not fn:
            raise RuntimeError("provider is already bound")
        atoms = a.numel()
        edges = idx.shape[1]
        if (
            not self.engine.supports_energy()
            or not 0 < atoms <= self.limit
            or not edges
            or any(
                t is None or t.device != self.device
                for t in (a, n, local, idx, vec, mask, dest, dp, source, sp)
            )
            or any(
                t.dtype != torch.int64 for t in (a, n, local, idx, dest, dp, source, sp)
            )
            or vec.dtype != torch.float32
            or n.shape != (1,)
            or local.shape != (1,)
            or dp.shape != sp.shape
            or dp.shape != (atoms + 1,)
            or dest.shape != source.shape
            or dest.shape != (edges,)
        ):
            self.count["unsupported"] += 1
            return None
        cap = next((b for b in self.engine.buckets if b >= edges), None)
        if cap is None:
            self.count["overflow"] += 1
            return None
        key = f"{atoms}_{cap}"
        self.count[key] += 1
        self.visits[key] += 1
        if self.visits[key] < self.min_uses:
            self.count["deferred"] += 1
            return None
        if self.invoke is None:

            def invoke(t, num, payload, index, r, m, *unused):
                loc, dptr, sptr, dorder, sorder = unpack(
                    payload, t.numel(), index.shape[1]
                )
                return fn(t, num, loc, index, r, m, dorder, dptr, sorder, sptr)

            self.invoke = invoke
            self.owner = fn
        packed = pack(local, dest, dp, source, sp, cap)
        return self.engine.run(self.invoke, a, n, packed, idx, vec, mask, *([None] * 8))
