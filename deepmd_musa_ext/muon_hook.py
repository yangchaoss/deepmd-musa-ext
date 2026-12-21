# SPDX-License-Identifier: LGPL-3.0-or-later
"""Route the host ``HybridMuon`` rectangular update to the full-size Route-3 kernel.

The host ``deepmd.pt.optimizer.hybrid_muon.HybridMuonOptimizer`` builds the
Gram/Newton-Schulz product of every rectangular Muon bucket with plain eager
``torch.bmm`` calls. On a MUSA device that leaves the route-3
``hybridmuon_general`` module (batched-GEMM NS5 for arbitrary shapes and group
lengths) unused.

:func:`install` binds one process-wide hook at plugin mount time.  A bucket is
handed to Route 3 only when the exact arithmetic there reproduces the host step:
a single FP32 matrix on ``musa``, one update sample, the host's constant
``coeff * sqrt(max(rows, cols))`` scaling (``lr_adjust <= 0``), no weight decay
and a Magma score.  Every other bucket keeps the host-native Newton-Schulz and
is counted with the reason it was declined, so a caller can prove the hook is
not silently idling.  No environment variable is read.

The host hands this method an *already Nesterov-corrected* update, has already
applied weight decay, and applies the result itself as ``p -= lr * delta``.
Route 3 therefore runs with ``use_momentum=False`` (the momentum buffer is
written exactly once, by the host) and unit damping (Magma is applied once, by
the host), and the delta is returned through the host's own apply list.
"""

from __future__ import annotations

import math
import threading
from typing import Any, Callable

LOCK = threading.RLock()
ORIGINALS: dict[str, Callable[..., Any]] = {}
STATE: dict[str, Any] = {
    "installed": False,
    "apply_matrix_group": None,
    "route3_module": None,
    "reason": None,
    "general_muon_calls": 0,
    "buckets_declined": 0,
    "decline_reasons": {},
}


def bucket_supported(
    device: Any,
    dtype: Any,
    batch_size: int,
    lr_adjust: float,
    weight_decay: float,
    magma_scales: Any,
) -> str | None:
    """Return why a bucket must keep the host Newton-Schulz, or ``None``."""
    if getattr(device, "type", None) != "musa":
        return "device"
    if dtype != _torch_float32():
        return "dtype"
    if batch_size != 1:
        return "batch"
    if lr_adjust > 0:
        return "lr_adjust"  # Route 3 has no match-RMS mode
    if weight_decay > 0:
        return "weight_decay"
    if magma_scales is None:
        return "magma"
    return None


def _torch_float32() -> Any:
    import torch

    return torch.float32


def make_gram_hook(
    original: Callable[..., Any], apply_matrix_group: Callable[..., Any]
) -> Callable[..., Any]:
    """Wrap the host rectangular-bucket step so Route 3 serves the plain cases."""

    def _process_merged_gram_buckets(
        self: Any, *, gram_buckets, out_params, out_deltas, **kwargs
    ) -> None:
        pending: dict[Any, Any] = {}
        lr_adjust = kwargs["lr_adjust"]
        lr_adjust_coeff = kwargs["lr_adjust_coeff"]
        magma_scales_map = kwargs["magma_scales_map"]
        for key, entries in gram_buckets.items():
            rows, cols, device, dtype = key
            param = entries[0][0]["param"]
            declination = bucket_supported(
                device,
                dtype,
                entries[0][0]["batch_size"],
                lr_adjust,
                _weight_decay(self, param),
                magma_scales_map.get(id(param)),
            )
            if declination is not None:
                STATE["buckets_declined"] += 1
                reasons = STATE["decline_reasons"]
                reasons[declination] = reasons.get(declination, 0) + 1
                pending[key] = entries
                continue
            # ``entries[0][1]`` is already the host's Nesterov update and the
            # host applies the returned delta as ``p -= lr * delta``, so the
            # scale carries no learning rate; Magma damping is the host's job.
            delta = entries[0][1].clone().reshape(param.shape)
            apply_matrix_group(
                (delta,),
                (param,),
                None,
                None,
                (lr_adjust_coeff * math.sqrt(float(max(rows, cols))),),
                (1.0,),
                (1.0,),
                0.0,
                False,
                False,
            )
            out_params.append(param)
            out_deltas.append(delta)
            STATE["general_muon_calls"] += 1
        if pending:
            original(
                self,
                gram_buckets=pending,
                out_params=out_params,
                out_deltas=out_deltas,
                **kwargs,
            )
        return None

    return _process_merged_gram_buckets


def _weight_decay(optimizer: Any, param: Any) -> float:
    """Return the decay of the parameter group owning ``param``."""
    for group in getattr(optimizer, "param_groups", ()):
        for candidate in group["params"]:
            if candidate is param:
                return float(group.get("weight_decay", 0.0))
    return 0.0


def install(receipt: dict[str, Any] | None = None) -> bool:
    """Bind the Route-3 general ``HybridMuon`` hook once; return whether it is live."""
    with LOCK:
        if STATE["installed"]:
            return True
        try:
            import deepmd_musa_replay.hybridmuon_general as route3
        except ModuleNotFoundError:
            STATE["reason"] = "route-3 hybridmuon_general is not installed"
            return False
        apply_matrix_group = getattr(route3, "apply_matrix_group", None)
        if not callable(apply_matrix_group):
            STATE["reason"] = "route-3 hybridmuon_general has no apply_matrix_group"
            return False
        try:
            from deepmd.pt.optimizer import hybrid_muon
        except ModuleNotFoundError:
            STATE["reason"] = "host HybridMuon optimizer is not installed"
            return False
        name = "_process_merged_gram_buckets"
        original = getattr(hybrid_muon.HybridMuonOptimizer, name, None)
        if not callable(original):
            STATE["reason"] = "host HybridMuon optimizer has no Gram bucket step"
            return False
        ORIGINALS[name] = original
        setattr(
            hybrid_muon.HybridMuonOptimizer,
            name,
            make_gram_hook(original, apply_matrix_group),
        )
        STATE.update(
            installed=True,
            apply_matrix_group=apply_matrix_group,
            route3_module="deepmd_musa_replay.hybridmuon_general",
            reason=None,
        )
        if receipt is not None:
            receipt.setdefault("hooks", []).append("route3:hybridmuon_general_apply_step")
            receipt["general_muon"] = True
        return True


def stats() -> dict[str, Any]:
    """Return the hook state and its hit counters."""
    with LOCK:
        return {
            "installed": STATE["installed"],
            "route3_module": STATE["route3_module"],
            "reason": STATE["reason"],
            "general_muon_calls": STATE["general_muon_calls"],
            "buckets_declined": STATE["buckets_declined"],
            "decline_reasons": dict(STATE["decline_reasons"]),
        }


def reset_for_tests() -> None:
    """Undo :func:`install` and clear state; intended for isolated unit tests."""
    with LOCK:
        try:
            from deepmd.pt.optimizer import hybrid_muon
        except ModuleNotFoundError:
            hybrid_muon = None
        if hybrid_muon is not None:
            for name, original in ORIGINALS.items():
                setattr(hybrid_muon.HybridMuonOptimizer, name, original)
        ORIGINALS.clear()
        STATE.update(
            installed=False,
            apply_matrix_group=None,
            route3_module=None,
            reason=None,
            general_muon_calls=0,
            buckets_declined=0,
            decline_reasons={},
        )
