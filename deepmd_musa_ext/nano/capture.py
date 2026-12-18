# SPDX-License-Identifier: LGPL-3.0-or-later
"""Limit MP31 graph creation to windows reachable before the next host event."""

from __future__ import annotations

import os
from contextlib import contextmanager

_FLAG = "DPA4C_NO_G2000"


@contextmanager
def capture_policy(cfg):
    """Skip only a provably unused graph, respecting any caller-supplied policy."""
    bound = cfg.num_steps - cfg.start_step
    if cfg.display_in_training and cfg.disp_freq > 0:
        bound = min(bound, cfg.disp_freq)
    if cfg.save_freq > 0:
        bound = min(bound, cfg.save_freq)
    if bound >= 2000 or _FLAG in os.environ:
        yield False
        return
    # Pinned MP31 uses getenv, including for empty or zero-valued strings.
    os.environ[_FLAG] = "1"
    try:
        yield True
    finally:
        os.environ.pop(_FLAG, None)
