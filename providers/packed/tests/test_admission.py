# SPDX-License-Identifier: LGPL-3.0-or-later
"""CPU probes of packed admission. No dependency on a live hardware registry."""

from collections import Counter
from unittest.mock import Mock

import pytest
import torch

from deepmd_musa_ext.packed import PackedReplay


def provider():
    # CPU tensors let these cases reach the provider's real predicates. Only
    # the accelerator engine is substituted. Device execution has a separate test.
    p = PackedReplay.__new__(PackedReplay)
    p.device = torch.device("cpu")
    p.engine = Mock()
    p.engine.supports_energy.return_value = True
    p.engine.buckets = (4, 8)
    p.limit = 3
    p.min_uses = 1
    p.count, p.visits = Counter(), Counter()
    p.invoke = p.owner = None
    return p


def inputs(e=3):
    local = torch.tensor([2])
    idx = torch.tensor([[1], [0]], dtype=torch.int64).expand(2, e)
    order = torch.arange(e)
    return (
        torch.tensor([0, 1]),
        local,
        local,
        idx,
        torch.ones((e, 3)),
        torch.ones(e, dtype=torch.bool),
        order,
        torch.tensor([0, e, e]),
        order,
        torch.tensor([0, 0, e]),
    )


@pytest.mark.parametrize(
    "reason", ["empty", "overflow", "atoms", "fp64", "metadata", "runtime"]
)
def test_preflight_refusal(reason):
    p = provider()
    args = list(inputs({"empty": 0, "overflow": 9}.get(reason, 3)))
    if reason == "atoms":
        p.limit = 1
    elif reason == "fp64":
        args[4] = args[4].double()
    elif reason == "metadata":
        args[-1] = args[-1][1:]
    elif reason == "runtime":
        p.engine.supports_energy.return_value = False
    assert p.run(Mock(), *args) is None
    p.engine.run.assert_not_called()
    assert p.count == {"overflow" if reason == "overflow" else "unsupported": 1}


def test_per_bucket_admission_and_rebinding():
    p = provider()
    p.min_uses = 2
    fn = Mock()
    for n in (3, 5):
        assert p.run(fn, *inputs(n)) is None
    p.engine.run.assert_not_called()
    assert p.run(fn, *inputs(4)) is p.engine.run.return_value
    assert p.count == {"deferred": 2, "2_4": 2, "2_8": 1}
    with pytest.raises(RuntimeError, match="bound"):
        p.run(Mock(), *inputs(4))
    p.clear()
    p.engine.clear.assert_called_once()
    assert p.invoke is None and p.owner is None and not p.visits
    assert p.run(Mock(), *inputs()) is None


def test_preserve_public_call_order():
    p = provider()
    args = inputs(4)
    p.engine.run.side_effect = lambda fn, *xs: fn(*xs)
    result = p.run(lambda *xs: xs, *args)
    assert len(result) == 10
    for x, y in zip(args, result):
        assert torch.equal(x, y)


def test_engine_error_propagates_once():
    p = provider()
    p.engine.run.side_effect = RuntimeError("submitted")
    fn = Mock()
    with pytest.raises(RuntimeError, match="submitted"):
        p.run(fn, *inputs())
    p.engine.run.assert_called_once()
    fn.assert_not_called()
