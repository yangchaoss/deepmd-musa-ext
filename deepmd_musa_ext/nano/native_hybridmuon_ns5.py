# SPDX-License-Identifier: LGPL-3.0-or-later
"""Optional R3-H MUSA C++ NS5 orthogonalizer for the native HybridMuon step.

The native optimizer still owns momentum, Adam, weight decay, scaling and
Magma damping. This adapter replaces only the rectangular/square NS call with
the separately built R3-H C++ kernel; binaries stay outside this source wheel.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any


_RECT = (70, 96)
_SQUARE = (96, 96)
_SCALE = 0.18 * math.sqrt(96.0)


class NativeHybridMuonNS5Orthogonalizer:
    """Route HybridMuon NS calls through the R3-H ten-matrix C++ interface."""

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
            "cxx_rect_calls": 0,
            "cxx_square_calls": 0,
            "native_fallback_shapes": [],
        }
        hybrid_muon._batched_newton_schulz_orth = self._square_hook
        self._buffers: dict[tuple[Any, ...], tuple[list[Any], list[Any]]] = {}

    def bind_native_fallback(self, fallback: Any) -> None:
        """Retain the installed eager implementation for unmatched shapes."""
        if not callable(fallback):
            raise TypeError("native HybridMuon fallback must be callable")
        self._native_fallback = fallback

    def __call__(self, updates: Any) -> Any:
        shape = tuple(updates.shape[-2:])
        if shape == _RECT:
            self.receipt["cxx_rect_calls"] += 1
            return self._apply(updates, _RECT)
        if len(self.receipt["native_fallback_shapes"]) < 32:
            self.receipt["native_fallback_shapes"].append(shape)
        if self._native_fallback is None:
            raise ValueError(f"no native fallback is bound for rectangular shape {shape}")
        return self._native_fallback(updates)

    def _orthogonalize_square(self, updates: Any) -> Any:
        if tuple(updates.shape[-2:]) != _SQUARE:
            if len(self.receipt["native_fallback_shapes"]) < 32:
                self.receipt["native_fallback_shapes"].append(
                    tuple(updates.shape[-2:])
                )
            return self._original_square(updates)
        self.receipt["cxx_square_calls"] += 1
        return self._apply(updates, _SQUARE)

    def _apply(self, updates: Any, active_shape: tuple[int, int]) -> Any:
        torch = self._torch
        if updates.ndim == 2:
            input_batch = updates.unsqueeze(0)
            squeeze = True
        elif updates.ndim == 3:
            input_batch = updates
            squeeze = False
        else:
            raise ValueError("HybridMuon NS5 expects a matrix or matrix batch")
        if tuple(input_batch.shape[-2:]) != active_shape:
            raise ValueError(f"R3-H NS5 supports matrix shape {active_shape}")
        if input_batch.dtype != torch.float32 or input_batch.device.type != "musa":
            raise ValueError("R3-H HybridMuon NS5 requires FP32 MUSA updates")
        if not input_batch.is_contiguous():
            input_batch = input_batch.contiguous()

        batch = int(input_batch.shape[0])
        capacity = 6 if active_shape == _RECT else 4
        if batch > capacity:
            raise ValueError(f"R3-H NS5 supports at most {capacity} matrices of this shape")
        key = (input_batch.device, active_shape)
        buffers = self._buffers.get(key)
        if buffers is None:
            updates10 = [
                torch.zeros(shape, dtype=torch.float32, device=input_batch.device)
                for shape in (_RECT,) * 6 + (_SQUARE,) * 4
            ]
            params10 = [torch.zeros_like(value) for value in updates10]
            buffers = (updates10, params10)
            self._buffers[key] = buffers
        updates10, params10 = buffers
        start = 0 if active_shape == _RECT else 6
        for index in range(batch):
            updates10[start + index].copy_(input_batch[index])
        for index in range(capacity):
            if index >= batch:
                updates10[start + index].zero_()
        for parameter in params10:
            parameter.zero_()

        self._native.apply_(updates10, params10, learning_rate=1.0)
        output = torch.stack(
            [params10[start + index].mul_(-1.0 / _SCALE) for index in range(batch)],
            dim=0,
        )
        return output[0] if squeeze else output

    def close(self) -> None:
        if getattr(self._module, "_batched_newton_schulz_orth", None) is self._square_hook:
            self._module._batched_newton_schulz_orth = self._original_square
        self._native.close()
        self._buffers.clear()


def native_hybridmuon_ns5_factory(*, build_dir: str | Path) -> NativeHybridMuonNS5Orthogonalizer:
    return NativeHybridMuonNS5Orthogonalizer(build_dir)
