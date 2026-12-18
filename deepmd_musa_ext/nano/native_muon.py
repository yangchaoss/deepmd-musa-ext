"""Use the original HybridMuon with a gradient-only A01 graph."""

from __future__ import annotations

import ctypes as ct
import hashlib
import json
import os
from pathlib import Path

import numpy as np

SOURCE = "6a879f183d2a7db0492e0cc12a155510203313d20a9e666cca30e6bc18167e32"


def extract_spec(t):
    import torch
    from deepmd.pt.optimizer import hybrid_muon
    from nano_structure import _nano_structure

    if (
        os.getenv("NANO_NATIVE_MUON") != "1"
        or os.getenv("DPA4C_TF_MODE") != "2"
        or os.getenv("DPA4C_FHFF_ON") != "0"
        or os.getenv("DPA4C_TF_POLISH_STOP") is not None
        or t.is_distributed
        or t.sharding.enabled
        or t.multi_task
        or getattr(t, "full_validator", None) is not None
        or getattr(t, "ema_full_validator", None) is not None
        or t.model_ema is not None
        or t.enable_ema
        or t.gradient_max_norm != 0
        or type(t.optimizer) is not hybrid_muon.HybridMuonOptimizer
        or hashlib.sha256(Path(hybrid_muon.__file__).read_bytes()).hexdigest() != SOURCE
        or len(t.optimizer.param_groups) != 1
        or type(t.scheduler) is not torch.optim.lr_scheduler.LambdaLR
        or t.scheduler.optimizer is not t.optimizer
    ):
        raise ValueError("expected the validated unsharded FP32 HybridMuon trainer")
    return _nano_structure(t)


def check(rc):
    if rc:
        raise RuntimeError(f"gradient graph failed ({rc})")


def layout(w, binding=None):
    if binding is None:
        import abi as binding
    import torch

    params = w.params
    group = w.trainer.optimizer.param_groups[0]
    if (
        w.types.tolist() != [23, 26, 27]
        or params["T"].shape != (119, 8)
        or len(params) != 17
        or len(group["params"]) != 17
        or {id(p) for p in group["params"]} != {id(p) for p in params.values()}
    ):
        raise ValueError("expected the A01 parameter layout")
    slots = []
    grads = {}
    for k, p in params.items():
        if (
            p.dtype != torch.float32
            or not p.is_contiguous()
            or p.device.type != "musa"
            or not p.requires_grad
        ):
            raise ValueError("all parameters must be contiguous trainable MUSA FP32")
        g = grads[k] = torch.zeros_like(p)
        if k == "T":
            for j, row in enumerate(w.types.tolist()):
                slots.append((8 * j, 8, p[row].data_ptr(), g[row].data_ptr()))
        else:
            slots.append(
                (
                    getattr(binding, "OFF_" + k.upper()),
                    p.numel(),
                    p.data_ptr(),
                    g.data_ptr(),
                )
            )
    return grads, sorted(slots)


class Gradients:
    def __init__(self, w, binding=None):
        import torch

        self.w = w
        self.o = w.trainer.optimizer
        self.s = w.trainer.scheduler
        self.grads, slots = layout(w, binding)
        self.live = tuple(
            (k, p, p.data_ptr(), self.grads[k].data_ptr()) for k, p in w.params.items()
        )
        offset, width, live, grad = zip(*slots)
        i, p = ct.c_int, ct.c_void_p
        lib = w.lib
        lib.nano_bind_grad.argtypes = [p, p, p, p, p, i]
        lib.nano_begin_grad.argtypes = [p, i]
        lib.nano_grad.argtypes = [p, p, i]
        lib.nano_check_grad.argtypes = [p, i]
        torch.musa.synchronize()
        check(
            lib.nano_bind_grad(
                w.handle,
                (ct.c_uint64 * 19)(*live),
                (ct.c_uint64 * 19)(*grad),
                (i * 19)(*offset),
                (i * 19)(*width),
                len(slots),
            )
        )
        self.bound = False

    def contract(self, original):
        g = self.o.param_groups[0]
        fields = {k: v for k, v in g.items() if k not in ("params", "lr")}
        raw = json.dumps([original, SOURCE, fields], sort_keys=True, allow_nan=False)
        return hashlib.sha256(raw.encode()).hexdigest()

    def begin(self, step):
        import torch

        w = self.w
        if (
            w.poisoned
            or not w.scheduled
            or not w.handle
            or not 0 <= step < w.n
            or self.s.last_epoch != step
            or w.trainer.optimizer is not self.o
            or np.float32(self.s.get_last_lr()[0]) != w.lr32[step]
        ):
            raise ValueError("invalid starting optimizer state")
        torch.musa.synchronize()
        self.stream = torch.musa.current_stream()
        self.handle = self.stream.musa_stream
        for k, p, ptr, gptr in self.live:
            if p.data_ptr() != ptr or self.grads[k].data_ptr() != gptr:
                raise ValueError("stale captured tensor")
            p.grad = self.grads[k]
        check(w.lib.nano_begin_grad(w.handle, step))
        w.pos = step
        self.bound = True

    def recipe_matches(self):
        t = self.w.trainer
        return t.model_ema is None and t.gradient_max_norm == 0

    def check_step(self):
        import torch

        w = self.w
        t = w.trainer
        pos = w.pos
        if (
            not self.bound
            or w.poisoned
            or not w.handle
            or pos >= w.n
            or self.s.last_epoch != pos
            or t.optimizer is not self.o
            or t.scheduler is not self.s
            or not self.recipe_matches()
            or torch.musa.current_stream().musa_stream != self.handle
            or np.float32(self.o.param_groups[0]["lr"]) != w.lr32[pos]
            or any(
                p.grad is not self.grads[k]
                or p.data_ptr() != ptr
                or p.grad.data_ptr() != gptr
                for k, p, ptr, gptr in self.live
            )
        ):
            raise RuntimeError("modified native optimizer or gradient buffers")

    def backward(self):
        """Write standard gradients on the caller stream without advancing the optimizer."""
        self.check_step()
        w = self.w
        w.poisoned = True
        check(w.lib.nano_grad(w.handle, self.handle, w.pos))

    def step(self, replay=None):
        w = self.w
        t, pos = w.trainer, w.pos
        self.backward()
        if replay is None:
            t._optimizer_step()
        else:
            if replay.w is not w:
                raise ValueError("wrong replay owner")
            replay()
        if self.s.last_epoch != pos + 1:
            raise RuntimeError("optimizer did not advance the scheduler exactly once")
        w.pos = pos + 1
        w.poisoned = False

    def fence(self):
        w = self.w
        if not self.bound or w.poisoned or self.s.last_epoch != w.pos:
            raise RuntimeError("incomplete native update")
        self.stream.synchronize()
        check(w.lib.nano_check_grad(w.handle, w.pos))
