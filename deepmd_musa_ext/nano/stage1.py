# SPDX-License-Identifier: LGPL-3.0-or-later
"""Opt-in A01 GPU windows. Keep the original optimizer and all PyTorch parameters."""

from __future__ import annotations

import ctypes as ct
import os
from pathlib import Path

import numpy as np


def decay_table(values):
    """Losslessly compress a positive piecewise-constant native schedule."""
    rates = np.asarray(values)
    if (
        rates.dtype != np.float32
        or rates.ndim != 1
        or not len(rates)
        or not np.isfinite(rates).all()
        or not (rates > 0).all()
    ):
        raise ValueError("expected a positive FP32 schedule")
    changes = np.flatnonzero(rates[1:] != rates[:-1]) + 1
    interval = int(changes[0]) if len(changes) else len(rates)
    slots = np.ascontiguousarray(rates[::interval])
    if not np.array_equal(np.repeat(slots, interval)[: len(rates)], rates):
        raise ValueError("irregular schedule")
    return interval, slots


def check(code, label):
    if code:
        raise RuntimeError(f"device Adam {label} failed ({code})")


def configure(lib):
    p = ct.c_void_p
    i = ct.c_int
    lib.nano_init.argtypes = [p, ct.c_char_p, p, i, i, ct.POINTER(p)]
    lib.nano_init.restype = i
    lib.nano_fill.argtypes = [p, p, i, i]
    lib.nano_fill.restype = i
    lib.nano_commit.argtypes = [p, ct.c_uint64, i]
    lib.nano_commit.restype = i
    lib.nano_free.argtypes = [p, p]
    lib.nano_free.restype = None


class DeviceAdam:
    """Single-owner windows. No externally visible partially committed step."""

    def __init__(self, worker, *, device_schedule=True):
        if __package__:
            from .assets import load_abi

            abi = load_abi()
        else:
            import abi
        import torch

        w = worker
        t = w.trainer
        o = t.optimizer
        s = t.scheduler
        if (
            not w.handle
            or w.poisoned
            or not w.scheduled
            or w.pos < 1
            or w.pos >= w.n
            or w.norm != 1
            or w.adam != (0.9, 0.999, 1e-8)
            or type(o) is not torch.optim.Adam
            or len(o.param_groups) != 1
            or type(s) is not torch.optim.lr_scheduler.LambdaLR
            or s.optimizer is not o
            or s.last_epoch != w.pos
            or s._step_count != w.pos + 1
            or (
                (t.model_ema is not None or t.gradient_max_norm > 0)
                and w.recipe is None
            )
            or t.is_distributed
            or t.multi_task
            or os.getenv("DPA4C_TF_MODE") != "2"
            or os.getenv("DPA4C_FHFF_ON") != "0"
        ):
            raise ValueError("requires a synchronized plain Adam FP32 Nano worker")
        group = o.param_groups[0]
        table = w.params["T"]
        if (
            table.shape != (119, 8)
            or table.device.type != "musa"
            or len(w.params) != 17
            or set(group["params"]) != set(w.params.values())
            or len(group["params"]) != 17
            or any(
                group.get(k, False)
                for k in (
                    "weight_decay",
                    "maximize",
                    "amsgrad",
                    "differentiable",
                    "capturable",
                    "fused",
                )
            )
            or (*group["betas"], group["eps"]) != w.adam
            or np.float32(group["lr"]) != w.lr32[w.pos]
            or np.float32(s.get_last_lr()[0]) != w.lr32[w.pos]
        ):
            raise ValueError("incompatible native Adam state")
        active = w.types.tolist()
        if (
            not 1 <= len(active) <= 8
            or sorted(set(active)) != active
            or min(active) < 0
            or max(active) >= 119
        ):
            raise ValueError("invalid element mapping")
        self.ptr = ct.c_void_p()
        self.w = w
        self.closed = False
        self.o = o
        self.s = s
        self.pos = w.pos
        self.tracked = []
        self.steps = []
        self.links = []
        self.live = None
        live_state = getattr(w, "live_state", False)
        self.staging = (
            None
            if live_state
            else torch.empty(
                (3, abi.N_PARAMS), dtype=torch.float32, device=table.device
            )
        )
        covered = np.zeros(abi.N_PARAMS, bool)
        covered[len(active) * 8 : 64] = True
        for name, p in w.params.items():
            state = o.state[p]
            step = state["step"]
            # Native --restart may map scalar counters onto the model device.
            if (
                step.numel() != 1
                or step.item() != w.pos
                or (step.device.type != "cpu" and step.device != p.device)
            ):
                raise ValueError("invalid Adam counter")
            self.steps.append(step)
            offset = getattr(abi, "OFF_" + name.upper())
            width = len(active) * 8 if name == "T" else p.numel()
            if covered[offset : offset + width].any() or offset + width > abi.N_PARAMS:
                raise ValueError("invalid native parameter layout")
            covered[offset : offset + width] = True
            for j, dest in enumerate((p, state["exp_avg"], state["exp_avg_sq"])):
                if (
                    dest.dtype != torch.float32
                    or dest.device != table.device
                    or dest.shape != p.shape
                    or not dest.is_contiguous()
                ):
                    raise ValueError("requires contiguous native FP32 state")
                self.tracked.append(dest)
                if live_state:
                    continue
                if name == "T":
                    if j and np.any(
                        np.delete(dest.detach().cpu().numpy(), active, axis=0)
                    ):
                        raise ValueError("inactive row has nonzero history")
                    for index, target in enumerate(active):
                        self.links.append(
                            (
                                dest[target].detach(),
                                self.staging[j, 8 * index : 8 * (index + 1)],
                            )
                        )
                else:
                    self.links.append(
                        (
                            dest.detach(),
                            self.staging[j, offset : offset + width].view_as(dest),
                        )
                    )
        if not covered.all():
            raise ValueError("incomplete parameter layout")
        self.device = table.device
        if w.recipe is not None:
            w.recipe.bind(self)
        self.versions = self._versions()
        self.signature = self._signature()
        self.calls = 0
        self.scheduled_steps = 0
        self.interval, slots = decay_table(w.lr32)
        self.slots = len(slots)
        folder = Path(abi.__file__).parent / "build"
        # The experimental host owns both ABIs, including the appended recipe fields.
        self.lib = (
            w.lib
            if hasattr(w.lib, "nano_init")
            else ct.CDLL(str(folder / "libstage1.so"))
        )
        configure(self.lib)
        o.zero_grad(set_to_none=True)
        if live_state:
            if not device_schedule or w.recipe is not None:
                raise ValueError("live state requires plain scheduled Adam")
            from .live import Live

            self.live = Live(w, abi)
            self.tracked.extend(self.live.grads.values())
            self.versions = self._versions()
        if device_schedule:
            try:
                check(
                    self.lib.nano_init(
                        w.handle,
                        os.fsencode(folder / "schedule.mubin"),
                        slots.ctypes.data,
                        len(slots),
                        self.interval,
                        ct.byref(self.ptr),
                    ),
                    "schedule verification",
                )
            except Exception:
                w.poisoned = True
                self.close()
                raise

    def _versions(self):
        return [(p.data_ptr(), p._version) for p in self.tracked]

    def _signature(self):
        group = self.o.param_groups[0]
        return (
            tuple(
                group.get(k)
                for k in (
                    "lr",
                    "betas",
                    "eps",
                    "weight_decay",
                    "amsgrad",
                    "maximize",
                    "capturable",
                    "fused",
                    "differentiable",
                )
            ),
            self.w.recipe.signature() if self.w.recipe else None,
            tuple(id(p) for p in group["params"]),
            tuple(
                (
                    id(p),
                    *(
                        id(self.o.state[p][k])
                        for k in ("step", "exp_avg", "exp_avg_sq")
                    ),
                )
                for p in self.w.params.values()
            ),
            tuple((x._version, x.item()) for x in self.steps),
        )

    def advance(self, count):
        import torch

        w = self.w
        if (
            self.closed
            or w.poisoned
            or not w.handle
            or w.pos != self.pos
            or type(count) is not int
            or count <= 0
            or self.pos + count > w.n
            or self.s.last_epoch != self.pos
            or self.o is not w.trainer.optimizer
            or self.s is not w.trainer.scheduler
            or self.signature != self._signature()
            or self.versions != self._versions()
        ):
            raise RuntimeError("uncommitted or modified native state")
        try:
            if self.live:
                self.live.guard()
            if self.ptr:
                check(
                    self.lib.nano_fill(w.handle, self.ptr, self.pos, count), "schedule"
                )
            w.run_steps(count)
            if w.recipe is not None:
                w.recipe.collect(self.pos, count)
            if self.live:
                self.live.finish(self.tracked, count)
            else:
                self._copy_state()
            with torch.no_grad():
                for step in self.steps:
                    step.fill_(w.pos)
            self._end_window(count)
        except Exception:
            w.poisoned = True
            raise

    def _copy_state(self):
        import torch

        w = self.w
        check(
            self.lib.nano_commit(
                w.handle, self.staging.data_ptr(), self.staging.numel()
            ),
            "commit",
        )
        if (
            not torch.isfinite(self.staging).all().item()
            or self.staging[2].amin().item() < 0
        ):
            raise FloatingPointError("nonfinite device state or negative Adam variance")
        with torch.no_grad():
            for dest, src in self.links:
                dest.copy_(src)

    def _end_window(self, count):
        import torch

        w = self.w
        # Skip intermediate LambdaLR calls. Its output depends only on epoch.
        self.s.last_epoch = w.pos - 1
        self.s._step_count += count - 1
        self.s.step()
        if self.s.last_epoch != w.pos or (
            w.pos < w.n and np.float32(self.o.param_groups[0]["lr"]) != w.lr32[w.pos]
        ):
            raise RuntimeError("scheduler offset mismatch")
        torch.musa.current_stream(self.device).synchronize()
        self.versions = self._versions()
        self.signature = self._signature()
        self.pos = w.pos
        self.calls += 1
        self.scheduled_steps += count if self.ptr else 0

    def close(self):
        if self.ptr:
            self.lib.nano_free(self.w.handle, self.ptr)
            self.ptr = ct.c_void_p()
        self.closed = True

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def contract_hash(plan, raw, types, adam, mean, inv, bias, rcut):
    """Lock the continuation to its data and schedule, independent of trained weights."""
    import hashlib

    digest = hashlib.sha256(b"nano-device-adam-v1")

    def add(value):
        a = np.ascontiguousarray(value)
        digest.update(str((a.dtype.str, a.shape)).encode())
        digest.update(a.tobytes())

    for key in sorted(set(plan) - {"initial"}):
        add(plan[key])
    for item in (types, adam, mean, inv, bias, rcut):
        add(item)
    for systems, _ in raw:
        add(len(systems))
        for datasets in systems:
            add(len(datasets))
            for data in datasets:
                for key in sorted(data):
                    value = data[key]
                    if value is None:
                        digest.update(b"none")
                    else:
                        add(value)
    return digest.hexdigest()


def sync_to_engine(worker, step):
    """Load all active weights and both moments, rebuilding the derived transpose."""
    if __package__:
        from . import adam_start
        from .assets import load_abi

        abi = load_abi()
    else:
        import abi
        import adam_start

    if not 0 < step < worker.n or worker.poisoned:
        raise ValueError("invalid restart offset")
    w, m, v = adam_start.native_state(worker, step)
    worker.poisoned = True
    setter = worker.lib.dpa4c_engine_set_adam_state
    setter.argtypes = [ct.c_void_p, abi._c_f32p, abi._c_f32p]
    setter.restype = ct.c_int
    check(
        worker.lib.dpa4c_engine_set_weights(worker.handle, abi._ptr_f32(w)),
        "set_weights",
    )
    check(setter(worker.handle, abi._ptr_f32(m), abi._ptr_f32(v)), "set_moments")
    worker.pos = step
    worker.poisoned = False


def restore_checkpoint(worker):
    """Only accept a native restart that matches the device schedule and data."""
    trainer = worker.trainer
    step = int(trainer.trainer_config.start_step)
    if (
        not trainer.restart_training
        or trainer.scheduler.last_epoch != step
        or trainer._unwrapped.train_infos.get("nano_device_contract") != worker.contract
    ):
        raise ValueError("native restart does not match device Adam schedule")
    sync_to_engine(worker, step)
    trainer.scheduler._step_count = step + 1


def mark_checkpoint(worker):
    if (
        not worker.handle
        or worker.poisoned
        or worker.trainer.scheduler.last_epoch != worker.pos
    ):
        raise RuntimeError("cannot save an incomplete device window")
    if __package__ and hasattr(worker, "frame_origin"):
        from .sampling import ORIGIN

        worker.trainer._unwrapped.train_infos[ORIGIN] = worker.frame_origin
    worker.trainer._unwrapped.train_infos["nano_device_contract"] = worker.contract
