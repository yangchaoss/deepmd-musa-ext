# SPDX-License-Identifier: LGPL-3.0-or-later
"""Explicit single-device BS1 training. No PyTorch callback per update."""

from __future__ import annotations

import ctypes
import hashlib
import os
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np

if __package__:
    from .assets import load_abi

    a = load_abi()
else:
    import abi as a


def checked(code, what):
    if code:
        raise RuntimeError(f"{what} failed: {code}")


class NanoFastEngine:
    def __init__(self, trainer):
        self.trainer = trainer
        self.handle = None
        self.pos = 0
        self.recipe = None
        self.gradients = None
        self.live_state = False
        self.poisoned = False

    def close(self):
        if self.handle:
            self.lib.dpa4c_engine_destroy(self.handle)
            self.handle = None

    def prepare(self, seed, *, device_adam=False, native_muon=False, native_grad=False):
        if self.handle or self.pos:
            raise RuntimeError("create a fresh engine per training session")
        t = self.trainer
        cfg = t.trainer_config
        grad_only = native_muon or native_grad
        if sum((device_adam, native_muon, native_grad)) > 1:
            raise ValueError("choose one optimizer owner")
        restart = bool(
            (device_adam or grad_only) and cfg.start_step and t.restart_training
        )
        if (
            (cfg.start_step and not restart)
            or not cfg.display_in_training
            or cfg.disp_freq < 1
            or cfg.num_steps < 1
        ):
            raise ValueError(
                "requires a fresh run or device Adam restart, positive display frequency and nonempty schedule"
            )
        special = (
            t.model_ema is not None or t.enable_ema or not t.gradient_max_norm <= 0
        )
        if native_grad:
            from .native_grad import NativeGradients, extract_spec

            spec = extract_spec(t)
        elif native_muon:
            from native_muon import Gradients, extract_spec

            spec = extract_spec(t)
        elif special:
            if not device_adam:
                raise ValueError("clipping and EMA require scheduled device Adam")
            if __package__:
                from .recipe import Recipe, extract_spec
            else:
                from recipe import Recipe, extract_spec

            spec = extract_spec(t)
        else:
            spec = a._extract_dpa4c_spec(t)
        if (
            not spec
            or spec["loss_obj"].intensive_ener_virial
            or (bool(t.optimizer.state) != restart)
            or any(
                t.optimizer.param_groups[0].get(k, False)
                for k in ("maximize", "differentiable")
            )
        ):
            raise ValueError(
                "requires single-task DPA4C Nano, plain Adam and non-intensive E/F MSE"
            )
        key = spec["model_key"]
        systems = [t.training_data_by_task[key], t.validation_data_by_task[key]]
        if any(d is None for d in systems) or int(t.valid_numb_batch_by_task[key]) != 1:
            raise ValueError("requires one validation batch per display")
        raw = [a._read_raw_systems(d) for d in systems]
        if any(d is None or not d[0] for d in raw):
            raise ValueError("static energy and force labels required")
        self.types = np.array(sorted(raw[0][1] | raw[1][1]), dtype=np.int32)
        k = len(self.types)
        self.params = spec["p_map"]
        n = self.params["T"].shape[0]
        if not 1 <= k <= a.K_MAX or self.types.min() < 0 or self.types.max() >= n:
            raise ValueError("element set outside the Nano kernel contract")
        local = np.full(n, -1, dtype=np.int32)
        local[self.types] = np.arange(k)
        # The shared schedule ABI needs three placeholder values in gradient-only mode.
        self.adam = (0.9, 0.999, 1e-8) if grad_only else (*spec["betas"], spec["eps"])
        folder = Path(a.__file__).parent / "build"
        self.live_state = device_adam and os.getenv("DP_NANO_OPTIMIZER") == "live"
        if self.live_state:
            from . import live

            if special or k != 3 or n != 119 or not __package__:
                raise ValueError(
                    "live state expects plain Adam with three active elements"
                )
            folder = folder / "live"
            live.verify(folder)
        self.lib, module = a._load_musa_lib(
            folder / "gradient" if grad_only else folder
        )
        desc = spec["desc"]
        mean = np.ascontiguousarray(
            desc.mean.detach().cpu().numpy().reshape(70), dtype=np.float32
        )
        inv = np.ascontiguousarray(
            1 / desc.stddev.detach().cpu().numpy().astype(np.float32).reshape(70)
        )
        self.handle = self.lib.dpa4c_engine_create(
            os.fsencode(module), k, a._ptr_f32(mean), a._ptr_f32(inv)
        )
        if not self.handle:
            raise RuntimeError("engine_create failed")
        bias = spec["am"].out_bias[0, :, 0].detach().cpu().numpy().astype(np.float64)
        pools = [
            a._build_and_upload_dataset(
                self.lib, self.handle, i, r[0], d, local, k, bias, spec["rcut"]
            )
            for i, (r, d) in enumerate(zip(raw, systems))
        ]
        a.torch.musa.empty_cache()
        initial = a._pack_weights(self.params, self.types)
        checked(
            self.lib.dpa4c_engine_set_weights(self.handle, a._ptr_f32(initial)),
            "set_weights",
        )
        self.n = int(cfg.num_steps)
        loss = spec["loss_obj"]
        self.lr = np.array(
            t.lr_schedule.value(np.arange(self.n, dtype=np.int64)), dtype=np.float64
        ).reshape(self.n)
        rates = self.lr / loss.starter_learning_rate
        self.lr32 = np.ascontiguousarray(self.lr, dtype=np.float32)
        self.pe = np.ascontiguousarray(
            loss.limit_pref_e + (loss.start_pref_e - loss.limit_pref_e) * rates
        )
        self.pf = np.ascontiguousarray(
            loss.limit_pref_f + (loss.start_pref_f - loss.limit_pref_f) * rates
        )
        self.norm = 2 if loss.intensive_ener_virial else 1
        if __package__:
            from .sampling import ORIGIN, capture_origin, frame_plan

            self.frame_origin = (
                t._unwrapped.train_infos[ORIGIN]
                if restart
                else capture_origin(systems, raw, a.dp_random._RANDOM_GENERATOR, seed)
            )
            self.ids, self.val = frame_plan(
                systems, raw, self.frame_origin, seed, self.n, cfg.disp_freq
            )
        else:
            a.dp_random.seed(seed)

            def sample(pool):
                ids = pool[0].next_batch()
                if len(ids) != 1:
                    raise ValueError("Stage 0 supports only one frame per step")
                return int(ids[0])

            self.ids = np.fromiter(
                (sample(pools[0]) for _ in range(self.n)), dtype=np.int32, count=self.n
            )
            display = sorted({1, *range(cfg.disp_freq, self.n + 1, cfg.disp_freq)})
            self.val = {
                i: np.array([sample(pools[1])], dtype=np.int32) for i in display
            }
        counts = np.array(
            [d["nat"] for system in raw[0][0] for d in system for _ in range(d["nf"])]
        )
        if (
            len(counts) != pools[0][1]
            or self.ids.min() < 0
            or self.ids.max() >= len(counts)
        ):
            raise ValueError("bad frame offsets")
        plan = {
            "ids": self.ids,
            "natoms": counts[self.ids],
            "validation": np.concatenate(list(self.val.values())),
            "lr": self.lr32,
            "pe": self.pe,
            "pf": self.pf,
            "initial": initial,
        }
        if device_adam or grad_only:
            if __package__:
                from .stage1 import contract_hash
            else:
                from stage1 import contract_hash

            self.contract = contract_hash(
                plan, raw, self.types, self.adam, mean, inv, bias, spec["rcut"]
            )
            if self.live_state:
                live.prepare(self, folder)
                self.contract = hashlib.sha256(
                    ("live-adam-v1:" + self.contract).encode()
                ).hexdigest()
            if grad_only:
                self.gradients = (
                    NativeGradients(self, a) if native_grad else Gradients(self)
                )
                self.contract = self.gradients.contract(self.contract)
            elif special:
                if (
                    self.types.tolist() != [23, 26, 27]
                    or self.params["T"].shape != (119, 8)
                    or os.getenv("DPA4C_TF_MODE") != "2"
                    or os.getenv("DPA4C_FHFF_ON") != "0"
                    or os.getenv("DPA4C_TF_POLISH_STOP") is not None
                ):
                    raise ValueError("recipe requires the A01 FP32 layout")
                self.recipe = Recipe(self)
                self.contract = self.recipe.contract(self.contract)
        if not __package__:
            np.savez("sequence.npz", **plan)
        self.plan = hashlib.sha256(
            b"".join(arr.tobytes() for arr in plan.values())
        ).hexdigest()
        start = time.monotonic()
        if __package__:
            from .capture import capture_policy

            scope = capture_policy(cfg)
        else:
            scope = nullcontext(False)
        with scope as skipped:
            if skipped:
                a.log.info("NanoFastEngine skipped unused 2000-step graph")
            rc = self.lib.dpa4c_engine_prepare_schedule(
                self.handle,
                1,
                self.n,
                1,
                a._ptr_i32(self.ids),
                a._ptr_f32(self.lr32),
                a._ptr_f64(self.pe),
                a._ptr_f64(self.pf),
                self.norm,
                *self.adam,
                cfg.disp_freq,
            )
        if rc not in (0, 1):
            raise RuntimeError(f"prepare_schedule: {rc}")
        self.scheduled = rc == 0
        if (self.recipe or self.gradients or self.live_state) and not self.scheduled:
            raise RuntimeError("recipe requires a scheduled graph")
        self.metrics = np.zeros(4, dtype=np.float32)
        self.valid = np.zeros(3, dtype=np.float64)
        a.log.info(
            "NanoFastEngine train=%s validation=%s scheduled=%s capture_s=%.4f",
            pools[0][1:],
            pools[1][1:],
            self.scheduled,
            time.monotonic() - start,
        )

    def run_steps(self, count):
        if self.gradients is not None:
            raise RuntimeError("native optimizer must own every step")
        if not self.handle or self.poisoned or count <= 0 or self.pos + count > self.n:
            raise ValueError("bad range or inactive engine")
        i = self.pos
        end = i + count
        frame = self.val.get(end)
        self.poisoned = True
        if self.scheduled:
            rc = self.lib.dpa4c_engine_run_scheduled_and_eval(
                self.handle,
                i,
                count,
                1 if frame is not None else -1,
                int(frame is not None),
                a._ptr_i32(frame) if frame is not None else None,
                float(self.pe[end - 1]),
                float(self.pf[end - 1]),
                self.norm,
                a._ptr_f32(self.metrics),
                a._ptr_f64(self.valid) if frame is not None else None,
            )
        else:
            rc = self.lib.dpa4c_engine_run_steps(
                self.handle,
                i + 1,
                count,
                1,
                a._ptr_i32(self.ids[i:]),
                a._ptr_f32(self.lr32[i:]),
                a._ptr_f64(self.pe[i:]),
                a._ptr_f64(self.pf[i:]),
                self.norm,
                *self.adam,
                a._ptr_f32(self.metrics),
            )
        checked(rc, "advance")
        self.pos = end
        self.poisoned = False

    def evaluate(self):
        if self.poisoned or not self.handle or self.pos not in self.val:
            raise ValueError("evaluation requires an active display boundary")
        if not self.scheduled:
            frame = self.val[self.pos]
            checked(
                self.lib.dpa4c_engine_eval_frames(
                    self.handle,
                    1,
                    1,
                    a._ptr_i32(frame),
                    float(self.pe[self.pos - 1]),
                    float(self.pf[self.pos - 1]),
                    self.norm,
                    a._ptr_f64(self.valid),
                ),
                "eval",
            )
        if not np.isfinite(self.valid).all() or not np.isfinite(self.metrics).all():
            raise FloatingPointError("nonfinite metrics")
        return self.metrics.copy(), self.valid.copy()

    def export_state(self):
        if self.live_state:
            raise RuntimeError("live optimizer state belongs to PyTorch")
        if not self.handle or self.poisoned:
            raise RuntimeError("inactive engine or failed update")
        w, m, v = np.empty((3, a.N_PARAMS), dtype=np.float32)
        checked(
            self.lib.dpa4c_engine_get_weights(self.handle, a._ptr_f32(w)), "weights"
        )
        get = self.lib.dpa4c_engine_get_adam_state
        get.argtypes = [ctypes.c_void_p, a._c_f32p, a._c_f32p]
        get.restype = ctypes.c_int
        checked(get(self.handle, a._ptr_f32(m), a._ptr_f32(v)), "get_adam")
        if not all(np.isfinite(x).all() for x in (w, m, v)) or (v < 0).any():
            raise FloatingPointError("invalid weights or Adam moments")
        a._unpack_weights_to_model(w, self.params, self.types)
        return {
            "step": self.pos,
            "plan": self.plan,
            "active": self.types.copy(),
            "weights": w,
            "exp_avg": m,
            "exp_avg_sq": v,
        }
