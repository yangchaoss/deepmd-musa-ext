# SPDX-License-Identifier: LGPL-3.0-or-later
"""Optional R3-H MUSA C++ HybridMuon step for the native optimizer.

The R3-H native kernels cover every DPA4C-Nano matrix shape: any
``(rows, cols)`` with ``min(rows, cols) <= 96`` and ``max(rows, cols) <= 128``
for the Muon/Gram path, or the square Newton-Schulz path, plus a device-side
bias-corrected Adam update for the non-matrix parameters.  This adapter replaces
the orthogonalizer call and exposes a single-launch folded step that also runs
Nesterov momentum, Magma damping, weight decay and Adam.  Binaries stay outside
this source wheel.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

_LOCAL_LIMIT = 96
_WIDE_LIMIT = 128
_MAX_MATRICES = 16
_MAX_ADAM = 16
_COEFF = 0.18


class NativeHybridMuonNS5Orthogonalizer:
    """Route all HybridMuon NS calls through the R3-H generalized kernels."""

    def __init__(self, build_dir: str | Path, *, native_cls: Any = None) -> None:
        if build_dir is None:
            raise ValueError("hybridmuon_build_dir must point to a private R3-H build")
        if native_cls is None:
            from deepmd_musa_replay.hybridmuon_native import NativeHybridMuonNS5

            native_cls = NativeHybridMuonNS5
        import deepmd.pt.optimizer.hybrid_muon as hybrid_muon

        self._torch = __import__("torch")
        self._native = native_cls(build_dir)
        self._module = hybrid_muon
        self._original_square = hybrid_muon._batched_newton_schulz_orth
        self._square_hook = self._orthogonalize_square
        self._native_fallback = None
        self.receipt = {
            "cxx_gram_calls": 0,
            "cxx_square_calls": 0,
            "cxx_matrices": 0,
            "native_fallback_shapes": [],
            "folded_steps": 0,
            "folded_fallbacks": 0,
        }
        hybrid_muon._batched_newton_schulz_orth = self._square_hook
        self._buffers: dict[tuple[Any, ...], tuple[list[Any], list[Any]]] = {}
        self._folded_original: Any = None

    def bind_native_fallback(self, fallback: Any) -> None:
        """Retain the installed eager implementation for out-of-range shapes."""
        if not callable(fallback):
            raise TypeError("native HybridMuon fallback must be callable")
        self._native_fallback = fallback

    @staticmethod
    def _supported(rows: int, cols: int) -> bool:
        return min(rows, cols) <= _LOCAL_LIMIT and max(rows, cols) <= _WIDE_LIMIT

    def _unsupported(self, shape: tuple[int, ...], updates: Any, fallback: Any = None) -> Any:
        if fallback is None:
            fallback = self._native_fallback
        if len(self.receipt["native_fallback_shapes"]) < 32:
            self.receipt["native_fallback_shapes"].append(tuple(shape))
        if fallback is None:
            raise ValueError(f"no native fallback is bound for shape {tuple(shape)}")
        return fallback(updates)

    def __call__(self, updates: Any) -> Any:
        """Gram-path orthogonalizer hook (rectangular merged buckets)."""
        self.receipt["cxx_gram_calls"] += 1
        return self._apply(updates)

    def _orthogonalize_square(self, updates: Any) -> Any:
        """Batched Newton-Schulz hook (square buckets)."""
        self.receipt["cxx_square_calls"] += 1
        return self._apply(updates, square_fallback=self._original_square)

    def _apply(self, updates: Any, square_fallback: Any = None) -> Any:
        torch = self._torch
        if updates.ndim < 2:
            return self._unsupported(updates.shape, updates, square_fallback)
        shape = tuple(updates.shape[-2:])
        rows, cols = shape
        if not self._supported(rows, cols):
            return self._unsupported(shape, updates, square_fallback)
        if updates.dtype != torch.float32 or updates.device.type != "musa":
            raise ValueError("R3-H HybridMuon NS5 requires FP32 MUSA updates")
        input_batch = updates.reshape(-1, rows, cols)
        batch = int(input_batch.shape[0])
        if batch > _MAX_MATRICES:
            return self._unsupported(shape, updates, square_fallback)

        key = (input_batch.device, shape, batch)
        buffers = self._buffers.get(key)
        if buffers is None:
            updates_n = [
                torch.empty(shape, dtype=torch.float32, device=input_batch.device)
                for _ in range(batch)
            ]
            params_n = [torch.zeros_like(value) for value in updates_n]
            buffers = (updates_n, params_n)
            self._buffers[key] = buffers
        updates_n, params_n = buffers
        for index in range(batch):
            updates_n[index].copy_(input_batch[index])
            params_n[index].zero_()

        scale = _COEFF * max(rows, cols) ** 0.5
        self._native.apply_step(updates_n, params_n, learning_rate=1.0)
        output = torch.stack([params_n[index].mul_(-1.0 / scale) for index in range(batch)])
        self.receipt["cxx_matrices"] += batch
        return output.reshape(updates.shape)

    def apply_optimizer_step(
        self,
        muon_entries: Sequence[Any],
        adam_entries: Sequence[Any],
        *,
        learning_rate: float,
        momentum: float,
        weight_decay: float,
        adam_betas: tuple[float, float],
        adam_eps: float,
        magma: bool,
    ) -> None:
        """Fold a full HybridMuon step into two native launches.

        ``muon_entries`` are ``(update, parameter, momentum_buffer, magma_score)``
        tuples and ``adam_entries`` are ``(grad, exp_avg, exp_avg_sq, parameter,
        step_size, bias_corr2)`` tuples, all FP32 MUSA tensors.
        """
        if muon_entries:
            updates = [entry[0] for entry in muon_entries]
            parameters = [entry[1] for entry in muon_entries]
            buffers = [entry[2] for entry in muon_entries]
            scores = [entry[3] for entry in muon_entries]
            self._native.apply_step(
                updates, parameters, learning_rate=learning_rate, momentum=momentum,
                momentum_buffers=buffers, weight_decay=weight_decay,
                magma_scores=scores if magma else None,
            )
        if adam_entries:
            self._native.apply_adam(
                [entry[0] for entry in adam_entries],
                [entry[1] for entry in adam_entries],
                [entry[2] for entry in adam_entries],
                [entry[3] for entry in adam_entries],
                [entry[4] for entry in adam_entries],
                [entry[5] for entry in adam_entries],
                beta1=adam_betas[0], beta2=adam_betas[1], eps=adam_eps,
            )

    def install_folded_step(self) -> None:
        """Route the whole HybridMuon Muon update through the R3-H kernels.

        The host ``HybridMuonOptimizer._step_impl`` spends most of its steady
        time in Python over the momentum, Magma and orthogonalization stages.
        The R3-H ``apply_step`` kernel folds Nesterov momentum, Magma-lite
        damping, weight decay and the Gram/Newton-Schulz update of a matrix
        into one launch, so replacing the Muon stage by a single native call
        removes that host cost while preserving the eager result.

        Only the default Muon configuration the fast_nano engine validates is
        served: a uniform Adam clock, ``lr_adjust <= 0`` (match-RMS scaling),
        Gram orthogonalization, single-block matrices inside the native shape
        range.  Anything else -- whole-step graph capture, per-parameter Adam
        clocks, oversized or batched matrices -- falls back to the untouched
        eager implementation with the orthogonalizer hook still installed.
        The Adam stage stays eager: it is cheap and its corrections live on
        the device.
        """
        if self._folded_original is not None:
            return
        torch = self._torch
        native = self._native
        cls = self._module.HybridMuonOptimizer
        original = cls._step_impl
        local_limit = _LOCAL_LIMIT
        wide_limit = _WIDE_LIMIT

        def _native_ready(opt: Any) -> bool:
            if getattr(opt, "_per_parameter_adam_clock", False):
                return False
            for group_idx, group in enumerate(opt.param_groups):
                if group["lr_adjust"] > 0 or not bool(group.get("enable_gram", True)):
                    return False
                for entry in opt._routing[group_idx]["muon_params"]:
                    rows, cols = entry["rows"], entry["cols"]
                    if entry["batch_size"] != 1:
                        return False
                    if tuple(entry["param"].shape) != (rows, cols):
                        return False
                    if min(rows, cols) > local_limit or max(rows, cols) > wide_limit:
                        return False
            return True

        def _folded_step_impl(opt: Any, grad_map: Any) -> None:
            if grad_map is not None or not _native_ready(opt):
                self.receipt["folded_fallbacks"] += 1
                return original(opt, grad_map)
            self.receipt["folded_steps"] += 1
            for group_idx, group in enumerate(opt.param_groups):
                route = opt._routing[group_idx]
                momentum = group["momentum"]
                weight_decay = float(group["weight_decay"])
                adam_betas = group["adam_betas"]
                lr_adjust = group["lr_adjust"]
                lr_adjust_coeff = float(group["lr_adjust_coeff"])
                magma_muon = bool(group.get("magma_muon", True))
                lr_device = group["lr_device"]
                adam_lr_factor = 1.0 if lr_adjust <= 0 else 1.0 / lr_adjust
                learning_rate = float(group["lr"])

                # --- Adam stage: the eager uniform-clock path, unchanged ---
                adam_params: list[Any] = []
                adam_decay_params: list[Any] = []
                adam_grads: list[Any] = []
                adam_exp_avgs: list[Any] = []
                adam_exp_avg_sqs: list[Any] = []
                for entries, decay in (
                    (route["adam_no_decay"], False),
                    (route["adam_decay"], True),
                ):
                    for entry in entries:
                        param = entry["param"]
                        grad = param.grad
                        if grad is None:
                            continue
                        state = opt.state[param]
                        if "exp_avg" not in state:
                            state["exp_avg"] = torch.zeros_like(param, dtype=torch.float32)
                            state["exp_avg_sq"] = torch.zeros_like(param, dtype=torch.float32)
                        adam_params.append(param)
                        adam_grads.append(grad.float())
                        adam_exp_avgs.append(state["exp_avg"])
                        adam_exp_avg_sqs.append(state["exp_avg_sq"])
                        if decay:
                            adam_decay_params.append(param)
                if adam_params:
                    if weight_decay > 0 and adam_decay_params:
                        opt._weight_decay_inplace(
                            adam_decay_params,
                            1.0 - lr_device * (adam_lr_factor * weight_decay),
                        )
                    group["beta1_pow_device"].mul_(adam_betas[0])
                    group["beta2_pow_device"].mul_(adam_betas[1])
                    opt._adam_update_moments(
                        adam_exp_avgs, adam_exp_avg_sqs, adam_grads,
                        adam_betas[0], adam_betas[1],
                    )
                    opt._adam_apply_updates(
                        adam_params, adam_exp_avgs, adam_exp_avg_sqs, [], [],
                        group, adam_lr_factor,
                    )

                # --- Muon stage: one folded R3-H launch ---
                updates: list[Any] = []
                parameters: list[Any] = []
                buffers: list[Any] = []
                scores: list[Any] = []
                for entry in route["muon_params"]:
                    param = entry["param"]
                    grad = param.grad
                    if grad is None:
                        continue
                    state = opt.state[param]
                    buffer = state.get("momentum_buffer")
                    if buffer is None:
                        buffer = torch.zeros_like(grad)
                        state["momentum_buffer"] = buffer
                    if grad.dtype != buffer.dtype:
                        grad = grad.to(dtype=buffer.dtype)
                    if magma_muon:
                        score = state.get("magma_score")
                        if (
                            score is None
                            or score.numel() != 1
                            or score.device != param.device
                        ):
                            score = torch.full(
                                (1,), 0.5, dtype=torch.float32, device=param.device
                            )
                            state["magma_score"] = score
                        scores.append(score)
                    updates.append(grad)
                    parameters.append(param)
                    buffers.append(buffer)
                if updates:
                    native.apply_step(
                        updates,
                        parameters,
                        learning_rate=learning_rate,
                        lr_adjust_coeff=lr_adjust_coeff,
                        momentum=momentum,
                        momentum_buffers=buffers,
                        weight_decay=weight_decay,
                        magma_scores=scores if magma_muon else None,
                    )

        cls._step_impl = _folded_step_impl
        self._folded_original = original

    def close(self) -> None:
        if self._folded_original is not None:
            self._module.HybridMuonOptimizer._step_impl = self._folded_original
            self._folded_original = None
        if getattr(self._module, "_batched_newton_schulz_orth", None) is self._square_hook:
            self._module._batched_newton_schulz_orth = self._original_square
        self._native.close()
        self._buffers.clear()


def native_hybridmuon_ns5_factory(*, build_dir: str | Path) -> NativeHybridMuonNS5Orthogonalizer:
    return NativeHybridMuonNS5Orthogonalizer(build_dir)
