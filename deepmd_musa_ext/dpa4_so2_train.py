# SPDX-License-Identifier: LGPL-3.0-or-later
"""MUSA-usable Triton SO(2) training value path for the DPA4 (SeZM) descriptor.

At plugin load the ext re-homes the DPA4 SeZM seam onto the
``deepmd.pt_expt.kernels.triton.sezm`` operators:

* the ``_use_triton`` device gates of the SeZM seam kernels widen from CUDA to
  MUSA, so a MUSA tensor takes the fused ``@triton.jit`` path instead of the
  eager fallback; the S5000 training step is launch-bound, so every fused
  kernel on the critical path -- the block GEMM, the segment softmax, the gated
  activation, the radial mix, the rotation core, the packed Wigner monomial
  builder, the force assembly, the packed attention and the value path's
  rotate/mix and mixing stack -- is re-homed rather than the value path alone;
* the segmented-broadcast adjoint is re-expressed as a search over the CSR
  offsets: torch_musa's ``repeat_interleave`` with a tensor ``repeats``
  argument stalls for over a second on these shapes, while the search stays
  differentiable and sub-millisecond.

The fused *training* value path -- ``make_cuda_so2_value`` bound to the Triton
composition -- is available but off by default.  On MUSA the hand-derived
second-order adjoint of that operator does not match its eager reference
(relative error 0.25-0.46 against a 1e-5 bound) and its force backward
segfaults, so it is enabled only through ``install(enable_fused_value_train=True)``
once the MUSA Triton second-order kernels are correct.

No environment variable is required: the CUDA-path selectors the host reads
at model-construction time are supplied as in-process defaults only when the
caller left them unset.
"""

from __future__ import annotations

import importlib
import os
from typing import Any

# The SeZM seam modules whose ``_use_triton`` gate decides kernel against
# eager fallback on the training step. The value path composes the rotate/mix
# stack, the rotation core and the packed Wigner monomial builder; the
# remaining entries are the descriptor's other fused seams, whose eager
# fallbacks are the launch overhead the step is bound by.
_GATE_MODULES = (
    "flash_atten",
    "force_assembly",
    "gated_activation",
    "radial_mix",
    "segment_softmax",
    "so2_block_gemm",
    "so2_rotation",
    "so2_value_path",
    "wigner_monomials",
)
_GATE_PREFIX = "deepmd.pt_expt.kernels.triton.sezm."
# Per-module accepted dtypes; the monomial builder is fixed at the working
# precision while the rest take any training dtype.
_GATE_DTYPES = {
    "wigner_monomials": ("float32",),
}
_GATE_DTYPES_DEFAULT = ("float32", "bfloat16", "float16")

# Triton-path selectors read at model-construction time; a caller-set value
# wins. ``DP_CUDA_TRAIN`` is deliberately absent: it would dispatch training to
# the CUDA ``so2_conv_train`` operator, and the MUSA replacement is opt-in.
_TRITON_DEFAULTS = {
    "DP_TRITON_TRAIN": "1",
    "DP_TRITON_INFER": "2",
}
# Re-enables the CUDA training-value selector for the opt-in fused value path.
_TRAIN_DEFAULTS = {"DP_CUDA_TRAIN": "1"}

_SEGMENT_BROADCAST = "_musa_segment_broadcast"

_INSTALLED = False
_RECEIPT: dict[str, Any] = {}


def _musa_segment_broadcast(grad_out: Any, order: Any, row_ptr: Any) -> Any:
    """Scatter a per-segment value back onto the rows of that segment.

    Adjoint of the CSR segment sum: slot ``i`` of the sorted view belongs to
    the largest segment ``s`` with ``row_ptr[s] <= i``, which the sorted
    offsets resolve directly. The gather and copy are differentiable ATen
    ops, so the second order of the value path composes without a fused
    backward of its own.
    """
    import torch

    seg = (
        torch.searchsorted(
            row_ptr.contiguous(),
            torch.arange(order.shape[0], device=order.device),
            right=True,
        )
        - 1
    )
    rows = grad_out.index_select(0, seg)
    out = grad_out.new_zeros((order.shape[0], *grad_out.shape[1:]))
    return out.index_copy(0, order, rows)


def _device_gate(dtypes: tuple[Any, ...]) -> Any:
    """Return a ``_use_triton`` predicate widened to the MUSA device."""

    def gate(tensor: Any) -> bool:
        return tensor.device.type in ("cuda", "musa") and tensor.dtype in dtypes

    return gate


def _patch_kernel_modules(torch: Any) -> list[str]:
    """Widen the Triton device gates of the SeZM seam modules."""
    patched: list[str] = []
    for short in _GATE_MODULES:
        module = importlib.import_module(_GATE_PREFIX + short)
        if not hasattr(module, "_use_triton"):
            continue
        names = _GATE_DTYPES.get(short, _GATE_DTYPES_DEFAULT)
        module._use_triton = _device_gate(tuple(getattr(torch, n) for n in names))
        patched.append(short)
    return patched


def _patch_mixing_stack_logits(value_path: Any) -> None:
    """Retain the gate-logit surfaces the second-order replay indexes."""
    if getattr(value_path, "_musa_logit_traversal", False):
        return
    original = value_path._stack_backward_traversal

    def traversal(*args: Any, **kwargs: Any) -> Any:
        kwargs["need_logit"] = True
        return original(*args, **kwargs)

    value_path._stack_backward_traversal = traversal
    value_path._musa_logit_traversal = True


class MusaSO2ValueTrain:
    """Fused Triton value stream for one MUSA ``SO2Convolution`` bound to training.

    Mirrors the CUDA training value-train contract: ``edge_runs`` builds the
    packed Wigner runs once per edge cache, and ``__call__`` runs the
    differentiable rotate-mix and mixing-stack operators.
    """

    def __init__(self, conv: Any, value_path: Any) -> None:
        from deepmd.pt_expt.kernels.cuda.dpa4.so2_conv import wigner_run_tables

        self._conv = conv
        self._vp = value_path
        run_coeff, _, run_exponents, _ = wigner_run_tables(conv.lmax)
        self._run_coeff_cpu = run_coeff
        self._run_coeff = None
        self._run_exponents = [int(v) for v in run_exponents.reshape(-1)]

    def _run_coefficients(self, device: Any, dtype: Any) -> Any:
        if (
            self._run_coeff is None
            or self._run_coeff.device != device
            or self._run_coeff.dtype != dtype
        ):
            self._run_coeff = self._run_coeff_cpu.to(device=device, dtype=dtype)
        return self._run_coeff

    def edge_runs(self, edge_cache: Any) -> Any:
        """Return the packed Wigner runs ``(E, (lmax+1)**2)`` for the cache."""
        import torch

        from deepmd.pt_expt.kernels.triton.sezm.wigner_monomials import (
            wigner_monomials,
        )

        store = getattr(edge_cache, "csr_cache", None)
        key = f"runs:{self._conv.lmax}"
        runs = None if store is None else store.get(key)
        if runs is None:
            quaternion = edge_cache.edge_quat
            monomials = wigner_monomials(
                quaternion, self._run_exponents, 2 * self._conv.lmax
            )
            runs = torch.matmul(
                monomials,
                self._run_coefficients(quaternion.device, monomials.dtype).transpose(
                    0, 1
                ),
            )
            if store is not None:
                store[key] = runs
        return runs

    def __call__(self, x: Any, edge_cache: Any, radial_feat: Any) -> Any:
        return self._vp(x, edge_cache, radial_feat)


def make_musa_so2_value(conv: Any) -> MusaSO2ValueTrain | None:
    """Build the MUSA training value entry for ``conv``, or None if unsupported."""
    from deepmd.pt_expt.kernels.triton.sezm.so2_value_path import (
        make_triton_value_path,
    )

    value_path = make_triton_value_path(conv)
    if value_path is None:
        return None
    return MusaSO2ValueTrain(conv, value_path)


def _patch_full_wigner(descriptor: Any) -> None:
    """Build the dense Wigner blocks the fused value path reads, in training."""
    if getattr(descriptor, "_musa_full_wigner", False):
        return
    original = descriptor._build_full_wigner

    def build_full_wigner(self: Any) -> bool:
        if self._in_training_mode():
            return True
        return original(self)

    descriptor._build_full_wigner = build_full_wigner
    descriptor._musa_full_wigner = True


def _patch_descriptor(value_path: Any) -> list[str]:
    """Bind the value-train factory and keep the dense Wigner blocks in training."""
    hooks: list[str] = []
    conv_train = importlib.import_module(
        "deepmd.pt_expt.kernels.cuda.dpa4.so2_conv_train"
    )
    conv_train.make_cuda_so2_value = make_musa_so2_value
    hooks.append("make_cuda_so2_value")

    import deepmd.dpmodel.descriptor.dpa4 as dpa4

    _patch_full_wigner(dpa4.DescrptDPA4)
    hooks.append("build_full_wigner")

    if not hasattr(value_path, _SEGMENT_BROADCAST):
        setattr(value_path, _SEGMENT_BROADCAST, _musa_segment_broadcast)
    value_path._segment_broadcast_op = _musa_segment_broadcast
    hooks.append("segment_broadcast")
    return hooks


def install(*, enable_fused_value_train: bool = False) -> dict[str, Any]:
    """Install the MUSA DPA4 Triton seam once per process.

    The default re-homes the SeZM seam kernels and applies the segment-broadcast
    fix. The fused *training* value path is added only when
    ``enable_fused_value_train`` is set, since its MUSA second-order adjoint is
    not yet numerically correct.
    """
    global _INSTALLED
    if _INSTALLED:
        return dict(_RECEIPT)

    receipt: dict[str, Any] = {
        "installed": False,
        "reason": None,
        "fused_value_train": bool(enable_fused_value_train),
        "hooks": [],
    }
    try:
        import torch
    except ModuleNotFoundError as exc:
        receipt["reason"] = f"torch is not installed: {exc}"
        _RECEIPT.clear()
        _RECEIPT.update(receipt)
        return dict(receipt)

    for key, value in _TRITON_DEFAULTS.items():
        os.environ.setdefault(key, value)
    if enable_fused_value_train:
        for key, value in _TRAIN_DEFAULTS.items():
            os.environ.setdefault(key, value)

    try:
        value_path = importlib.import_module(
            "deepmd.pt_expt.kernels.triton.sezm.so2_value_path"
        )
        receipt["hooks"].extend(f"gate:{n}" for n in _patch_kernel_modules(torch))
        value_path._segment_broadcast_op = _musa_segment_broadcast
        receipt["hooks"].append("segment_broadcast")
        if enable_fused_value_train:
            _patch_mixing_stack_logits(value_path)
            receipt["hooks"].append("mixing_stack:need_logit")
            receipt["hooks"].extend(_patch_descriptor(value_path))
    except ModuleNotFoundError as exc:
        receipt["reason"] = f"deepmd host unavailable: {exc}"
        _RECEIPT.clear()
        _RECEIPT.update(receipt)
        return dict(receipt)

    receipt["installed"] = True
    _INSTALLED = True
    _RECEIPT.clear()
    _RECEIPT.update(receipt)
    return dict(receipt)


def reset_for_tests() -> None:
    """Forget the one-time install; intended for isolated unit tests."""
    global _INSTALLED
    _INSTALLED = False
    _RECEIPT.clear()
