# SPDX-License-Identifier: LGPL-3.0-or-later
"""Device-agnostic graph capture for the general DPA path.

``MusaGraphRunner`` captures one callable once and replays it on the active
accelerator.  It prefers ``torch.musa.MUSAGraph`` on MUSA, falls back to
``torch.cuda.CUDAGraph`` on CUDA, and runs eagerly on CPU, so the same general
DPA step stays device-independent and the same runner can be exercised in
CPU-only unit tests.
"""

from __future__ import annotations

from typing import Any, Callable


class MusaGraphRunner:
    """Capture one fixed-bucket callable and replay it on the active device."""

    def __init__(
        self,
        device_type: str | None = None,
        *,
        capture_error_mode: str | None = None,
    ) -> None:
        self.device_type = device_type or "cpu"
        self.capture_error_mode = capture_error_mode
        self.capture_count = 0
        self.replay_count = 0
        self.eager_count = 0
        self.graph: Any = None
        self._fn: Callable[..., Any] | None = None
        self._args: tuple[Any, ...] = ()
        self._output: Any = None

    def _graph_factory(self) -> Any:
        if self.device_type == "musa":
            import torch

            musa = getattr(torch, "musa", None)
            if musa is not None and hasattr(musa, "MUSAGraph"):
                return musa.MUSAGraph
        if self.device_type == "cuda":
            import torch

            return torch.cuda.CUDAGraph
        return None

    def capture(self, fn: Callable[..., Any], *args: Any) -> Any:
        """Warm up once and capture the callable; a CPU device stays eager."""
        if self._fn is not None:
            raise RuntimeError("graph already captured")
        self._fn = fn
        self._args = args
        factory = self._graph_factory()
        if factory is None:
            self._output = fn(*args)
            self.eager_count += 1
            self.capture_count += 1
            return self._output
        self._output = fn(*args)
        graph = factory()
        with graph:
            self._output = fn(*args)
        self.graph = graph
        self.capture_count += 1
        return self._output

    def replay(self) -> Any:
        """Replay the captured callable (or rerun it eagerly on CPU)."""
        if self._fn is None:
            raise RuntimeError("graph has not been captured")
        self.replay_count += 1
        if self.graph is None:
            self._output = self._fn(*self._args)
            return self._output
        self.graph.replay()
        return self._output

    def release(self) -> None:
        self.graph = None

    def receipt(self) -> dict[str, Any]:
        return {
            "device_type": self.device_type,
            "captured": self.capture_count,
            "replays": self.replay_count,
            "eager": self.eager_count,
            "graph": self.graph is not None,
        }
