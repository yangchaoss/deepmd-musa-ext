# SPDX-License-Identifier: LGPL-3.0-or-later
"""Verify provider boundaries on CPU with a recording engine."""

import importlib
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest

import torch


@pytest.fixture()
def fixture(monkeypatch):
    engine = Mock()
    engine.supports_energy.return_value = True
    module = ModuleType("deepmd_musa_replay.engine")
    module.ShapeBucketGraphEngine = Mock(return_value=engine)
    monkeypatch.setitem(sys.modules, "deepmd_musa_replay.engine", module)
    name = "deepmd_musa_ext.validation"
    monkeypatch.delitem(sys.modules, name, raising=False)
    provider = importlib.import_module(name)
    real_device = torch.device

    def detect(device):
        if str(device) == "musa:0":
            return SimpleNamespace(type="musa", index=0)
        if str(device) == "musa":
            return SimpleNamespace(type="musa", index=None)
        return real_device(device)

    monkeypatch.setattr(
        provider, "torch", SimpleNamespace(device=detect, float32=torch.float32)
    )
    yield provider.ValidationReplay, engine, module.ShapeBucketGraphEngine
    sys.modules.pop(name, None)


@pytest.mark.parametrize("device", ["cpu", "musa"])
def test_device(fixture, device):
    cls, _engine, factory = fixture
    with pytest.raises(ValueError, match="indexed"):
        cls(device)
    factory.assert_not_called()


@pytest.mark.parametrize("ready,dtype", [(False, torch.float32), (True, torch.float64)])
def test_fallback_before_capture(fixture, ready, dtype):
    cls, engine, _factory = fixture
    v = cls("musa:0")
    engine.supports_energy.return_value = ready
    args = [torch.ones(1, dtype=dtype)] * 6
    assert v.run(lambda: None, *args) is None
    engine.run.assert_not_called()


def test_shape_budget_and_live_values(fixture):
    cls, engine, factory = fixture
    v = cls("musa:0", budget=1024, slots=2, graph_bytes=64)
    args, kwargs = factory.call_args
    assert args[1] == {"cache_budget_bytes": 1024}
    assert kwargs == {
        "buckets": tuple(range(8192, 1048577, 8192)),
        "slots": 2,
        "graph_bytes": 64,
    }

    def call(fn, *args):
        assert len(args) == 14 and args[6:] == (None,) * 8
        return fn(*args[:6])

    engine.run.side_effect = call
    nodes = torch.tensor([1, 2])
    vec = torch.ones((5, 3))
    inputs = (
        torch.arange(3),
        nodes,
        nodes,
        torch.zeros((2, 5), dtype=torch.long),
        vec,
        torch.ones(5, dtype=torch.bool),
    )
    weight = torch.tensor(2.0)

    def lower(*args):
        assert args[1] is nodes and args[4] is vec
        return weight * args[4].sum()

    first = v.run(lower, *inputs)
    weight.add_(1.0)
    second = v.run(lower, *inputs)
    assert first.item() == 30 and second.item() == 45
    v.clear()
    engine.clear.assert_called_once()


def test_backend_exception_propagates(fixture):
    cls, engine, _factory = fixture
    v = cls("musa:0")
    engine.run.side_effect = RuntimeError("device launch failed")
    with pytest.raises(RuntimeError, match="launch failed"):
        v.run(lambda: None, *([torch.ones(1)] * 6))
    assert engine.run.call_count == 1
