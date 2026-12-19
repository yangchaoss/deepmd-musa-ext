# SPDX-License-Identifier: LGPL-3.0-or-later
"""Verify scratch refusal during real MUSA graph capture on an idle device."""

import torch
import torch_musa  # noqa: F401

from deepmd_musa_ext.device import bind_device
from deepmd_musa_ext.runtime.workspace import WorkspaceManager


device = bind_device(0)
pool = WorkspaceManager(device, budget_bytes=16 << 20, reserve_bytes=1 << 30)
with pool.acquire("hot", 4096) as scratch:
    assert scratch is not None

x = torch.ones(16, device=device)
graph = torch.musa.MUSAGraph()
with torch.musa.graph(graph):
    assert torch.musa.is_current_stream_capturing()
    for key in ("hot", "cold"):
        with pool.acquire(key, 4096) as scratch:
            assert scratch is None, key
    y = x + 1
graph.replay()
graph.replay()
torch.musa.synchronize(device)
assert torch.equal(y, torch.full_like(y, 2))
stats = pool.stats()
assert stats["slots"] == 1 and stats["refusals"] == 2, stats
print({"device": str(device), "capture_refusals": stats["refusals"], "graph_replays": 2})
