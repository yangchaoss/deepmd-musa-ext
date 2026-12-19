# SPDX-License-Identifier: LGPL-3.0-or-later
"""Optional native EMA and global gradient clipping for scheduled Nano Adam."""

from __future__ import annotations

import ctypes as ct
import hashlib
import math
import os
import struct
from contextlib import contextmanager
from copy import copy
from pathlib import Path

import numpy as np


def _settings(t):
    import torch

    clip = float(t.gradient_max_norm)
    ema = t.model_ema
    if not math.isfinite(clip) or clip > np.finfo(np.float32).max:
        raise ValueError("nonfinite or out-of-range gradient_max_norm")
    if clip > 0 and ct.c_float(clip).value == 0:
        raise ValueError("gradient_max_norm underflows the device coefficient")
    if (
        os.getenv("NANO_DEVICE_RECIPE") != "1"
        or t.is_distributed
        or t.multi_task
        or t.sharding.enabled
        or type(t.optimizer) is not torch.optim.Adam
        or len(t.optimizer.param_groups) != 1
        or (ema is None and clip <= 0)
        or bool(t.enable_ema) != (ema is not None)
    ):
        raise ValueError(
            "requires opt-in unsharded single-task Nano Adam with EMA or clipping"
        )
    group = t.optimizer.param_groups[0]
    if (*group["betas"], group["eps"]) != (0.9, 0.999, 1e-8) or any(
        group.get(name, False)
        for name in (
            "weight_decay",
            "amsgrad",
            "maximize",
            "capturable",
            "differentiable",
            "fused",
        )
    ):
        raise ValueError("unsupported Adam recipe")
    decay = None
    if ema is not None:
        from deepmd.pt_expt.train.ema import ModelEMA

        decay = float(t.ema_decay)
        if type(ema) is not ModelEMA or not 0 <= decay < 1 or ema.decay != decay:
            raise ValueError("expected the configured native ModelEMA")
    return max(0.0, clip), decay


def extract_spec(t, *, gradient=False):
    """Inspect structure without disabling the real first step's native features."""
    if __package__:
        from .assets import load_abi

        abi = load_abi(recipe=not gradient, gradient=gradient)
    else:
        import abi

    if (
        t.model_ema is None
        and not getattr(t, "enable_ema", False)
        and t.gradient_max_norm <= 0
    ):
        return abi._extract_dpa4c_spec(t)
    _settings(t)
    probe = copy(t)
    probe.model_ema = None
    probe.gradient_max_norm = 0.0
    return abi._extract_dpa4c_spec(probe)


def _bytes(tensor):
    import torch

    return (
        tensor.detach()
        .contiguous()
        .reshape(-1)
        .view(torch.uint8)
        .cpu()
        .numpy()
        .tobytes()
    )


def _check(code, label):
    if code:
        raise RuntimeError(f"Nano recipe {label} failed ({code})")


class Recipe:
    """Associate one engine with the trainer's live EMA and clipping contract."""

    def __init__(self, w):
        self.w = w
        self.clip, self.decay = _settings(w.trainer)
        self.ema = w.trainer.model_ema
        self.clipped = 0
        self.max_norm = 0.0
        self.scalar_clamps = 0
        self.shadow = {}
        self.staging = None
        self.bound = False
        p, i, f = ct.c_void_p, ct.c_int, ct.c_float
        lib = w.lib
        lib.nano_recipe_init.argtypes = [p, ct.c_char_p, i, f, f]
        lib.nano_recipe_init.restype = i
        lib.nano_shadow_load.argtypes = [p, p]
        lib.nano_shadow_load.restype = i
        lib.nano_recipe_read.argtypes = [p, i, i, ct.c_uint64, p]
        lib.nano_recipe_read.restype = i
        path = Path(w.lib._name).parent / "recipe.mubin"
        weight = 0.0 if self.decay is None else 1.0 - self.decay
        _check(
            lib.nano_recipe_init(w.handle, os.fsencode(path), w.n, self.clip, weight),
            "init",
        )

    def contract(self, original_hash):
        """Keep the old schedule identity and include all enabled recipe settings."""
        digest = hashlib.sha256(b"nano-device-adam-v2\0")
        digest.update(original_hash.encode("ascii"))
        digest.update(
            struct.pack("!d?d", self.clip, self.ema is not None, self.decay or 0.0)
        )
        return digest.hexdigest()

    def signature(self):
        """Detect trainer, shadow, and recipe changes between committed windows."""
        t = self.w.trainer
        ema = t.model_ema
        return (
            os.getenv("NANO_DEVICE_RECIPE"),
            id(self),
            self.clip,
            self.decay,
            id(self.ema),
            id(t.model),
            t.is_distributed,
            t.multi_task,
            t.sharding.enabled,
            t.gradient_max_norm,
            t.enable_ema,
            id(ema),
            t.ema_decay if ema is not None else None,
            ema.decay if ema is not None else None,
            tuple((k, id(v)) for k, v in ema.shadow_params.items())
            if ema is not None
            else (),
            tuple(self.w.types.tolist()),
            id(self.staging),
        )

    def bind(self, device_adam):
        """Upload after the first native step or after native checkpoint restoration."""
        if __package__:
            from .assets import load_abi

            abi = load_abi()
        else:
            import abi
        import torch

        w = self.w
        if self.bound or device_adam.w is not w or w.poisoned or not 0 < w.pos < w.n:
            raise ValueError("requires one fresh recipe binding at a committed step")
        if self.ema is not w.trainer.model_ema or _settings(w.trainer) != (
            self.clip,
            self.decay,
        ):
            raise ValueError("recipe changed before handoff")
        if self.ema is None:
            self.bound = True
            return
        named = self.ema._named_model_parameters(w.trainer.model)
        shadows = self.ema.shadow_params
        aliases = {id(p): name for name, p in w.params.items()}
        if set(shadows) != {name for name, _ in named} or len(aliases) != len(w.params):
            raise ValueError("incomplete native EMA state")
        occupied = {p.data_ptr() for _, p in named}
        occupied.update(p.data_ptr() for p in device_adam.tracked)
        active = w.types.tolist()
        staging = torch.empty(
            abi.N_PARAMS, device=w.params["T"].device, dtype=torch.float32
        )
        links = []
        tracked = []
        mapping = {}
        for name, param in named:
            shadow = shadows[name]
            if (
                shadow.shape != param.shape
                or shadow.device != param.device
                or shadow.dtype != param.dtype
                or shadow.requires_grad
                or shadow.data_ptr() in occupied
                or not torch.isfinite(shadow).all().item()
            ):
                raise ValueError(f"invalid EMA tensor {name}")
            occupied.add(shadow.data_ptr())
            tracked.append(shadow)
            key = aliases.get(id(param))
            if key is None:
                if param.requires_grad or _bytes(shadow) != _bytes(param):
                    raise ValueError(f"unmapped or evolving EMA parameter {name}")
                tracked.append(param)
                continue
            if (
                key in mapping
                or shadow.dtype != torch.float32
                or not shadow.is_contiguous()
            ):
                raise ValueError(f"unsupported EMA layout {name}")
            mapping[key] = shadow
            offset = getattr(abi, "OFF_" + key.upper())
            if key == "T":
                # A zero-gradient live row is static only if its shadow agrees too.
                inactive = [i for i in range(param.shape[0]) if i not in active]
                if _bytes(shadow.cpu()[inactive]) != _bytes(
                    param.detach().cpu()[inactive]
                ):
                    raise ValueError("inactive EMA row differs from the live embedding")
                for j, row in enumerate(active):
                    start = offset + 8 * j
                    links.append((shadow[row], staging[start : start + 8]))
            else:
                links.append(
                    (shadow, staging[offset : offset + param.numel()].view_as(shadow))
                )
        if mapping.keys() != w.params.keys():
            raise ValueError("EMA does not cover all Adam parameters")
        packed = abi._pack_weights(mapping, w.types)
        _check(w.lib.nano_shadow_load(w.handle, packed.ctypes.data), "upload shadow")
        self.shadow = mapping
        self.staging = staging
        device_adam.tracked.extend(tracked)
        device_adam.links.extend(links)
        self.bound = True

    def collect(self, start, count):
        """Read a completed window before DeviceAdam publishes any of its links."""
        import torch

        w = self.w
        if (
            not self.bound
            or count <= 0
            or start < 1
            or start + count != w.pos
            or w.pos > w.n
        ):
            raise ValueError("invalid recipe window")
        norms = np.full(count, np.nan, np.float64) if self.clip else None
        _check(
            w.lib.nano_recipe_read(
                w.handle,
                start,
                count,
                0 if self.staging is None else self.staging.data_ptr(),
                0 if norms is None else norms.ctypes.data,
            ),
            "read",
        )
        if self.staging is not None and not torch.isfinite(self.staging).all().item():
            raise FloatingPointError("nonfinite EMA shadow")
        if norms is not None:
            if not np.isfinite(norms).all() or (norms < 0).any():
                w.trainer.nonfinite_grad_guard.update(torch.tensor(float("nan")))
                raise FloatingPointError("invalid global gradient norm")
            # Count only coefficients that actually shrink a gradient in FP32.
            factors = (ct.c_float(self.clip).value / (norms + 1e-6)).clip(max=1)
            self.clipped += int(np.count_nonzero(factors.astype(np.float32) < 1))
            self.max_norm = max(self.max_norm, float(norms.max()))

    @contextmanager
    def guarded_save(self, device_adam):
        """Allow only the temporary parameter swaps made by ModelEMA.apply_shadow."""
        d = device_adam
        if (
            not self.bound
            or d.w is not self.w
            or self.w.poisoned
            or d.pos != self.w.pos
        ):
            raise RuntimeError("cannot save an uncommitted recipe")
        if d.signature != d._signature() or d.versions != d._versions():
            raise RuntimeError("modified state before checkpoint")
        if self.ema is None:
            yield
            return
        before = [_bytes(x) for x in d.tracked]
        try:
            yield
            versions = d._versions()
            if (
                d.signature != d._signature()
                or [v[0] for v in versions] != [v[0] for v in d.versions]
                or [_bytes(x) for x in d.tracked] != before
            ):
                raise RuntimeError("EMA save changed the committed state")
            d.versions = versions
        except BaseException:
            self.w.poisoned = True
            raise


@contextmanager
def native_clip(worker):
    """Limit the MUSA FP64 clamp workaround to native clipping in this isolated worker."""
    policy = getattr(worker, "recipe", None) or getattr(worker, "gradients", None)
    if not getattr(policy, "clip", 0):
        yield
        return
    import torch
    from deepmd.pt_expt.train import training

    class ScalarClamp(torch.overrides.TorchFunctionMode):
        def __torch_function__(self, func, types, args=(), kwargs=None):
            kwargs = kwargs or {}
            if (
                func is torch.clamp
                and len(args) == 1
                and kwargs == {"max": 1.0}
                and args[0].ndim == 0
                and args[0].dtype == torch.float64
                and args[0].device.type == "musa"
            ):
                # This backend lacks ClampScalar for Double. Keep the coefficient
                # in double precision and copy back only the clamped scalar.
                policy.scalar_clamps += 1
                return torch.clamp(args[0].cpu(), max=1.0).to(args[0].device)
            return func(*args, **kwargs)

    original = training.clip_grad_norm_

    def clip(*args, **kwargs):
        with ScalarClamp():
            return original(*args, **kwargs)

    training.clip_grad_norm_ = clip
    try:
        yield
    finally:
        training.clip_grad_norm_ = original
