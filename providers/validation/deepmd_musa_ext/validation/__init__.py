# SPDX-License-Identifier: LGPL-3.0-or-later
"""Reuse graph lowers while in-place optimizer updates change the parameter values."""

from deepmd_musa_replay.engine import ShapeBucketGraphEngine

import torch


class ValidationReplay:
    """One private engine per validator. Keep the real frame and node axes."""

    def __init__(self, device, *, budget=6 << 30, slots=6, graph_bytes=512 << 20):
        self.device = torch.device(device)
        if self.device.type != "musa" or self.device.index is None:
            raise ValueError("expected indexed MUSA device")
        self.engine = ShapeBucketGraphEngine(
            self.device,
            {"cache_budget_bytes": budget},
            buckets=tuple(8192 * i for i in range(1, 129)),
            slots=slots,
            graph_bytes=graph_bytes,
        )

    def stream(self):
        return int(torch.musa.current_stream(self.device).musa_stream)

    def run(self, fn, *args):
        if not self.engine.supports_energy() or args[4].dtype != torch.float32:
            return None
        return self.engine.run(fn, *args, *([None] * 8))

    def clear(self):
        self.engine.clear()
