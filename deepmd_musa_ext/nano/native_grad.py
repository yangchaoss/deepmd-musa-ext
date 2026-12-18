# SPDX-License-Identifier: LGPL-3.0-or-later
"""Explicit experimental gradient handoff to the actual pt_expt optimizer."""

from __future__ import annotations

import hashlib
import json
import os
from contextlib import contextmanager

import numpy as np

from .native_muon import Gradients
from .recipe import native_clip


def extract_spec(t):
    """Admit only native optimizer types exercised against the pinned FP32 ABI."""
    import torch

    if not callable(getattr(t, "apply_gradients", None)):
        raise TypeError("the host lacks Trainer.apply_gradients")
    if len(t.optimizer.param_groups) != 1:
        raise ValueError("requires one native optimizer group")
    if type(t.optimizer) is not torch.optim.Adam:
        raise TypeError("unsupported optimizer for native gradient handoff")
    if t.enable_ema != (t.model_ema is not None) or not np.isfinite(
        t.gradient_max_norm
    ):
        raise ValueError("invalid clipping or EMA configuration")
    from .recipe import extract_spec as recipe_spec

    return recipe_spec(t, gradient=True)


@contextmanager
def _validation_frame(system, fid):
    """Read the scheduled validation frame through the original reporting code."""
    from .adam_start import batch_at

    batch = batch_at(system, fid)
    old = vars(system).get("get_batch")
    seen = False

    def take():
        nonlocal seen
        if seen:
            raise RuntimeError("multiple validation batches requested")
        seen = True
        return batch

    system.get_batch = take
    try:
        yield
        if not seen:
            raise RuntimeError("missing validation batch")
    finally:
        if old is None:
            del system.get_batch
        else:
            system.get_batch = old


class NativeGradients(Gradients):
    """Only the trainer updates parameters, gradients are never staged on the CPU."""

    def __init__(self, worker, binding):
        super().__init__(worker, binding)
        t = worker.trainer
        self.clip = float(t.gradient_max_norm)
        self.ema = t.model_ema
        self.decay = float(t.ema_decay) if self.ema is not None else None
        self.graph_report = os.getenv("DP_NANO_OPTIMIZER") == "native_report"
        if self.graph_report and (self.ema is not None or self.clip > 0):
            raise ValueError("graph reporting requires plain Adam")
        self.scalar_clamps = self.launches = self.reports = 0

    def recipe_matches(self):
        t = self.w.trainer
        return (
            t.model_ema is self.ema
            and self.clip == t.gradient_max_norm
            and (self.ema is None or self.decay == self.ema.decay == t.ema_decay)
        )

    def contract(self, original):
        group = self.o.param_groups[0]
        fields = {k: v for k, v in group.items() if k not in ("params", "lr")}
        values = [
            "native-report-v1" if self.graph_report else "native-grad-v1",
            original,
            type(self.o).__name__,
            fields,
            self.clip,
            self.decay,
        ]
        return hashlib.sha256(
            json.dumps(values, sort_keys=True, allow_nan=False).encode()
        ).hexdigest()

    def restore(self):
        w = self.w
        t = w.trainer
        step = int(t.trainer_config.start_step)
        info = t._unwrapped.train_infos
        if (
            not t.restart_training
            or not 0 < step < w.n
            or info.get("nano_device_contract") != w.contract
            or info.get("nano_gradient_step") != step
            or self.s.last_epoch != step
            or np.float32(self.s.get_last_lr()[0]) != w.lr32[step]
            or np.float32(self.o.param_groups[0]["lr"]) != w.lr32[step]
        ):
            raise ValueError("incompatible native gradient checkpoint")
        w.pos = step
        self.s._step_count = step + 1

    def _report(self):
        from .adam_start import native_step

        w = self.w
        t = w.trainer
        key = t.model_keys[0]
        if self.bound:
            self.fence()
            self.bound = False
        w.poisoned = True
        # The first update and baseline display retain the full native path.
        with native_clip(w):
            result = native_step(w, w.pos)
        with _validation_frame(
            t.validation_data_by_task[key], int(w.val[w.pos + 1][0])
        ):
            self.display = t.collect_display_results(
                t.training_tasks,
                active_task=t.training_tasks[key],
                step=w.pos,
                step_result=result,
            )
        self.reports += 1

    def _graph_report(self):
        """End a one-frame graph at the display step, then validate the updated model."""
        import torch

        from .engine import a, checked

        w = self.w
        i = w.pos
        frame = w.val[i + 1]
        if not self.bound:
            self.begin(i)
        self.check_step()
        self.fence()
        self.bound = False
        w.poisoned = True
        self.o.zero_grad(set_to_none=True)
        for k, p, _, _ in self.live:
            p.grad = self.grads[k]
        # This is the gradient-only driver. The one-step extent makes K56
        # write the actual training loss. Validation must wait for native Adam.
        w.metrics.fill(np.nan)
        pe, pf = float(w.pe[i]), float(w.pf[i])
        checked(
            w.lib.dpa4c_engine_run_scheduled_and_eval(
                w.handle, i, 1, -1, 0, None, pe, pf, w.norm, a._ptr_f32(w.metrics), None
            ),
            "report gradient",
        )
        if not np.isfinite(w.metrics[:3]).all() or min(w.metrics[:3]) < 0:
            raise FloatingPointError("invalid graph training metrics")
        w.trainer.apply_gradients()
        torch.musa.current_stream().synchronize()
        packed = a._pack_weights(w.params, w.types)
        checked(
            w.lib.dpa4c_engine_set_weights(w.handle, a._ptr_f32(packed)),
            "report weights",
        )
        w.valid.fill(np.nan)
        checked(
            w.lib.dpa4c_engine_eval_frames(
                w.handle, 1, 1, a._ptr_i32(frame), pe, pf, w.norm, a._ptr_f64(w.valid)
            ),
            "report validation",
        )
        if not np.isfinite(w.valid).all() or min(w.valid) < 0:
            raise FloatingPointError("invalid graph validation metrics")
        self.display = (
            dict(
                zip(
                    ("rmse_e", "rmse_f", "rmse"),
                    map(float, np.sqrt(w.metrics[:3].astype(np.float64))),
                )
            ),
            {
                "rmse_e": float(w.valid[0]),
                "rmse_f": float(w.valid[1]),
                "rmse": float(np.sqrt(w.valid[2])),
            },
        )
        self.launches += 1
        self.reports += 1

    def _gradient_step(self):
        w = self.w
        if not self.bound:
            self.begin(w.pos)
        self.o.zero_grad(set_to_none=True)
        for k, p, _, _ in self.live:
            p.grad = self.grads[k]
        self.backward()
        with native_clip(w):
            w.trainer.apply_gradients()
        self.launches += 1

    def advance(self, count):
        w = self.w
        if count < 1 or w.pos + count > w.n:
            raise ValueError("bad native gradient range")
        for _ in range(count):
            if (
                w.poisoned
                or not w.handle
                or w.trainer.optimizer is not self.o
                or w.trainer.scheduler is not self.s
                or not self.recipe_matches()
                or self.s.last_epoch != w.pos
                or np.float32(self.s.get_last_lr()[0]) != w.lr32[w.pos]
                or np.float32(self.o.param_groups[0]["lr"]) != w.lr32[w.pos]
            ):
                raise RuntimeError("native gradient state changed")
            if w.pos + 1 in w.val:
                if w.pos > 0 and self.graph_report:
                    self._graph_report()
                else:
                    self._report()
            else:
                self._gradient_step()
            if self.s.last_epoch != w.pos + 1:
                raise RuntimeError("expected one native scheduler step")
            w.pos += 1
            w.poisoned = False

    def checkpoint(self):
        from .stage1 import mark_checkpoint

        w = self.w
        if self.bound:
            self.fence()
        mark_checkpoint(w)
        w.trainer._unwrapped.train_infos["nano_gradient_step"] = w.pos
        w.trainer.save_checkpoint(w.pos)
