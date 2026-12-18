# SPDX-License-Identifier: LGPL-3.0-or-later
"""Pin complete PyTorch state for the opt-in MP31 gradient/Adam graph."""

from __future__ import annotations

import ctypes as ct
import os
from pathlib import Path

import numpy as np

from .assets import BINARY, checked

FILES = {
    "libdpa4c_train.so": "2be8961e95a90eec9816521388567f5955cfbb03b31d3d8d6407f6ec3826f53d",
    "live.mubin": "0d0f694863d85aee2232e2403969e781bff76c82ccc103844358e7287e9b390d",
    "dpa4c_train_kernels.mubin": BINARY["dpa4c_train_kernels.mubin"],
}


def verify(directory):
    for name, digest in FILES.items():
        checked(Path(directory) / name, digest)


def prepare(w, folder):
    lib = w.lib
    lib.nano_live_prepare.argtypes = [ct.c_void_p, ct.c_char_p]
    lib.nano_live_bind.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_int, ct.c_int]
    lib.nano_live_check.argtypes = [ct.c_void_p, ct.c_int]
    if lib.nano_live_prepare(w.handle, os.fsencode(folder / "live.mubin")):
        raise RuntimeError("live MP31 initialization failed")


def layout(entries, active):
    """Tile native addresses. Inactive rows have an explicit zero gradient."""
    if (
        len(active) != 3
        or sorted(set(active)) != active
        or active[0] < 0
        or active[-1] >= 119
    ):
        raise ValueError("expected three distinct ordered active rows")
    if len(entries) != 17 or "T" not in entries:
        raise ValueError("expected 17 named parameters")
    spans = []
    rows = []
    used = np.zeros(28921, dtype=bool)
    used[24:64] = True
    mapping = {row: 8 * i for i, row in enumerate(active)}
    for name, (offset, width, ptrs) in entries.items():
        if len(ptrs) != 4 or width <= 0 or any(p <= 0 or p % 4 for p in ptrs):
            raise ValueError("invalid native addresses")
        spans.extend((p, p + 4 * width) for p in ptrs)
        if name == "T" and (offset != 0 or width != 952):
            raise ValueError("invalid embedding")
        stride = 8 if name == "T" else 256
        for i in range(0, width, stride):
            n = min(stride, width - i)
            dest = mapping.get(i // 8, -1) if name == "T" else offset + i
            if dest >= 0:
                if dest + n > len(used) or used[dest : dest + n].any():
                    raise ValueError("conflicting packed slots")
                used[dest : dest + n] = True
            elif name != "T":
                raise ValueError("negative packed address")
            rows.append([*(p + 4 * i for p in ptrs), dest, n])
    spans.sort()
    if any(a[1] > b[0] for a, b in zip(spans, spans[1:])):
        raise ValueError("aliased native storage")
    if len(rows) > 256 or not used.all() or sum(row[-1] for row in rows) != 29809:
        raise ValueError("incomplete native coverage")
    return np.asarray(rows, dtype=np.int64)


class Live:
    def __init__(self, worker, abi):
        import torch

        self.w = worker
        self.owner = worker.trainer.optimizer
        self.grads = {}
        entries = {}
        if (
            self.owner._optimizer_step_pre_hooks
            or self.owner._optimizer_step_post_hooks
        ):
            raise ValueError("live Adam cannot skip optimizer hooks")
        for name, p in worker.params.items():
            state = self.owner.state[p]
            g = torch.zeros_like(p)
            self.grads[name] = g
            tensors = (p, g, state["exp_avg"], state["exp_avg_sq"])
            entries[name] = (
                getattr(abi, "OFF_" + name.upper()),
                p.numel(),
                [x.data_ptr() for x in tensors],
            )
        plan = layout(entries, worker.types.tolist())
        torch.musa.current_stream().synchronize()
        if worker.lib.nano_live_bind(
            worker.handle, plan.ctypes.data, len(plan), worker.pos
        ):
            raise RuntimeError("live state binding failed")
        for name, p in worker.params.items():
            p.grad = self.grads[name]
        self.tiles = len(plan)
        self.count = 0

    def guard(self):
        if any(p.grad is not self.grads[name] for name, p in self.w.params.items()):
            raise RuntimeError("changed native gradient storage")
        if (
            self.owner._optimizer_step_pre_hooks
            or self.owner._optimizer_step_post_hooks
        ):
            raise RuntimeError("optimizer hooks changed during live execution")

    def finish(self, tracked, count):
        import torch

        rc = self.w.lib.nano_live_check(self.w.handle, self.w.pos)
        torch.autograd.graph.increment_version(tracked)
        if rc:
            raise RuntimeError(f"live state clock or numerical check failed ({rc})")
        self.count += count
