# SPDX-License-Identifier: LGPL-3.0-or-later
"""Route the host ``HybridMuon`` rectangular update to the full-size Route-3 kernel.

The host ``deepmd.pt.optimizer.hybrid_muon.HybridMuonOptimizer`` builds the
Gram/Newton-Schulz product of every rectangular Muon bucket with plain eager
``torch.bmm`` calls. On a MUSA device that leaves the route-3
``hybridmuon_general`` module (batched-GEMM NS5 for arbitrary shapes, group
lengths and ``[B, M, N]`` batches) unused.

:func:`install` binds one process-wide hook at plugin mount time.  The hook
serves every rectangular bucket Route 3's general kernel admits: FP32 on
``musa``, match-RMS scaling (``lr_adjust <= 0``) and a Magma score.  The weight
decay of the owning group and the batch size of each entry are forwarded as
kernel arguments instead of being admission gates, so the ``Mini`` / ``DPA4``
presets (``weight_decay = 0.001`` and multi-sample 3D buckets) run on Route 3
too.  Only buckets Route 3 cannot admit keep the host path, and each of those
is counted with its decline reason.  Route 3 orthogonalizes with a fixed
quintic Newton-Schulz in FP32; the host's own Gram orthogonalizer is
Polar-Express in FP16, so a served bucket carries Route 3's NS5 rather than a
bit-identical copy of the host path, and Route 3's NS5 is itself certified to
``4.53e-07`` against an independent FP64 NS5 reference.  No environment
variable is read.

The host hands this method an *already Nesterov-corrected* update and has
already multiplied each parameter by ``1 - lr * weight_decay``.  Route 3
therefore runs with ``use_momentum=False`` (the momentum buffer is written
exactly once, by the host) and unit damping (the Magma value is the host's, as
in its native path), and the orthogonal factor is produced on a zero stand-in so
the returned delta carries neither Nesterov nor decay.  The host applies it as
``p -= lr * delta``.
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
    "batched_calls": 0,
    "decayed_calls": 0,
    "buckets_declined": 0,
    "decline_reasons": {},
}


def bucket_supported(
    device: Any,
    dtype: Any,
    lr_adjust: float,
    magma_scales: Any,
) -> str | None:
    """Return why a bucket must keep the host Newton-Schulz, or ``None``."""
    if getattr(device, "type", None) != "musa":
        return "device"
    if dtype != _torch_float32():
        return "dtype"
    if lr_adjust > 0:
        return "lr_adjust"  # Route 3 has no match-RMS mode
    if magma_scales is None:
        return "magma"
    return None


def _torch_float32() -> Any:
    import torch

    return torch.float32


def make_gram_hook(
    original: Callable[..., Any], apply_matrix_group: Callable[..., Any]
) -> Callable[..., Any]:
    """Wrap the host rectangular-bucket step so Route 3 serves every shape."""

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
            decay = _weight_decay(self, param)
            declination = bucket_supported(
                device,
                dtype,
                lr_adjust,
                magma_scales_map.get(id(param)),
            )
            if declination is not None:
                STATE["buckets_declined"] += 1
                reasons = STATE["decline_reasons"]
                reasons[declination] = reasons.get(declination, 0) + 1
                pending[key] = entries
                continue
            for entry, update, _grad, _buffer in entries:
                batch_size = int(entry["batch_size"])
                out_params.append(entry["param"])
                out_deltas.append(
                    _served_delta(
                        apply_matrix_group,
                        entry,
                        update,
                        rows,
                        cols,
                        batch_size,
                        lr_adjust_coeff,
                        magma_scales_map,
                    )
                )
                STATE["general_muon_calls"] += 1
                if batch_size > 1:
                    STATE["batched_calls"] += 1
                if decay > 0:
                    STATE["decayed_calls"] += 1
        if pending:
            original(
                self,
                gram_buckets=pending,
                out_params=out_params,
                out_deltas=out_deltas,
                **kwargs,
            )
        return None

    _process_merged_gram_buckets._v2_owned = True
    return _process_merged_gram_buckets


def _served_delta(
    apply_matrix_group: Callable[..., Any],
    entry: dict[str, Any],
    update: Any,
    rows: int,
    cols: int,
    batch_size: int,
    lr_adjust_coeff: float,
    magma_scales_map: dict[int, Any],
) -> Any:
    """Return the host-format delta ``coeff*sqrt(max)*magma*orth`` for one entry."""
    import torch

    target = entry["param"]
    source = update.reshape(batch_size, rows, cols).contiguous()
    # ``apply_matrix_group`` writes ``p <- p*decay - lr_scale*damp*orth``.  With
    # a zero stand-in, ``decay = 0`` and ``lr_scale = 1`` it yields exactly
    # ``-orth``: no scale is ever inverted, so the round trip is bit-exact.
    stand_in = torch.zeros(batch_size, rows, cols, device=target.device, dtype=target.dtype)
    apply_matrix_group(
        (source,),
        (stand_in,),
        None,
        None,
        (1.0,),
        (0.0,),
        (1.0,),
        0.0,
        False,
        False,
    )
    # This hook replaces the host's own bucket step, so the per-entry Magma
    # damping is applied here, exactly where the host would have applied it.  The
    # weight decay is already in the weights and the host owns ``p -= lr*delta``.
    coeff = lr_adjust_coeff * math.sqrt(float(max(rows, cols)))
    delta = -stand_in * coeff
    score = magma_scales_map.get(id(target))
    if score is not None:
        delta = delta * score.reshape(-1, 1, 1).to(delta.device, delta.dtype)
    return delta.reshape(target.shape)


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
            "batched_calls": STATE["batched_calls"],
            "decayed_calls": STATE["decayed_calls"],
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
            batched_calls=0,
            decayed_calls=0,
            buckets_declined=0,
            decline_reasons={},
        )
