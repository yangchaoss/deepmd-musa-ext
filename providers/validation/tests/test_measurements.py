# SPDX-License-Identifier: LGPL-3.0-or-later
"""Check reported speedups with first-use costs and the observed error bounds."""

import json
from pathlib import Path

import pytest


def test_two_orders_and_cold_start():
    raw = json.loads(Path(__file__).with_name("validation.json").read_text())
    arms = raw["five_calls"]

    def time_ms(k, include_first):
        row = arms[k]
        assert len(row["warm_ms"]) == 8 and len(row["cold_ms"]) == 2
        return sum(row["warm_ms"]) + (sum(row["cold_ms"]) if include_first else 0)

    for k, (warm, all_calls) in {
        "geometry": (1.12, 1.17),
        "graph": (2.25, 0.22),
        "both": (8.58, 0.23),
    }.items():
        assert time_ms("native", False) / time_ms(k, False) == pytest.approx(
            warm, abs=0.005
        )
        assert time_ms("native", True) / time_ms(k, True) == pytest.approx(
            all_calls, abs=0.005
        )
        assert set(arms[k]["max_abs"]) == {"energy", "force"}
        assert max(arms[k]["max_abs"].values()) < 0.001
        assert max(arms[k]["max_relative_rmse"].values()) < 0.01
    assert 8 * 9720 * 1000 / time_ms("both", False) == pytest.approx(134372, abs=1)
    series = raw["forty_calls"]
    assert len(series) == 2
    for trial, first in zip(series, (35, 33)):
        assert len(trial) == 40
        assert (
            next(
                i + 1
                for i in range(40)
                if all(p["both"] < p["native"] for p in trial[i:])
            )
            == first
        )
    totals = {k: sum(trial[-1][k] for trial in series) for k in ("native", "both")}
    assert totals["native"] / totals["both"] == pytest.approx(1.18, abs=0.005)
