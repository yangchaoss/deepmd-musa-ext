# SPDX-License-Identifier: LGPL-3.0-or-later
"""Stage 2 Gate Tests for modular ``deepmd_musa_ext.sezm`` and ``plugin.mount()``."""
from __future__ import annotations

import importlib
import os
import types

import pytest
import torch


def test_patch_dpa4_model_deleted():
    """Verify ``patch_dpa4_model`` is completely removed from ``deepmd_musa_ext.sezm``."""
    import deepmd_musa_ext.sezm as sezm
    import deepmd_musa_ext.sezm.sezm_so2_value as compat

    assert not hasattr(sezm, "patch_dpa4_model")
    assert not hasattr(compat, "patch_dpa4_model")


def test_policy_admission(monkeypatch):
    """Verify S5000 cost-model admission in ``speed`` and ``memory`` modes."""
    from deepmd_musa_ext.sezm import policy

    monkeypatch.delenv("DP_MUSA_POLICY", raising=False)
    assert policy.get_policy() == "speed"
    assert policy.allow_op("sezm_so2_value", lmax=3, C=128) is True
    assert policy.allow_op("sezm_so2_value", lmax=4, C=128) is False
    assert policy.allow_op("deepmd::sezm_so2_value_fwd", lmax=3, C=128) is True
    assert policy.allow_op("deepmd::sezm_so2_value_fwd", lmax=4, C=128) is False

    monkeypatch.setenv("DP_MUSA_POLICY", "memory")
    assert policy.get_policy() == "memory"
    assert policy.allow_op("sezm_so2_value", lmax=4, C=128) is True

    monkeypatch.delenv("DP_MUSA_POLICY", raising=False)
    assert policy.allow_op("dpa4_grid_pair", slots=12) is True
    assert policy.allow_op("dpa4_grid_pair", slots=9) is True
    assert policy.allow_op("dpa4_grid_pair", slots=27) is False

    for op in ("zonal_scatter", "flash_atten", "segment_softmax", "equiv_rmsnorm"):
        for lmax in range(1, 7):
            assert policy.allow_op(op, lmax=lmax) is True
        assert policy.allow_op(op, lmax=0) is False
        assert policy.allow_op(op, lmax=7) is False


def test_sezm_fallback_when_libs_missing(monkeypatch):
    """Missing ``.so`` libraries cleanly report unavailable without crashing."""
    import deepmd_musa_ext.sezm as sezm
    from deepmd_musa_ext.sezm import _abi
    from deepmd_musa_ext.sezm import sezm_so2_value as compat

    monkeypatch.setenv("DP_SEZM_LIB_DIR", "/nonexistent/sezm_lib_dir")
    assert _abi.init_libs("/nonexistent/sezm_lib_dir") is False
    try:
        assert sezm.sezm_available() is False
        assert sezm.register_deepmd_ops(None) == {}
        assert compat.register_musa_sezm() is False
    finally:
        monkeypatch.undo()
        _abi.init_libs(os.environ.get("DP_SEZM_LIB_DIR"))


def test_native_runtime_registration_graceful_and_active(monkeypatch):
    """``triton_runtime.install`` registers native levels+policy when host supports them."""
    from deepmd_musa_ext import triton_runtime
    from deepmd_musa_ext.sezm import policy

    triton_runtime._INSTALLED.clear()
    calls = []

    host = types.ModuleType(triton_runtime._HOST)
    host.register_dispatch_key = lambda dev, key: calls.append(("dispatch_key", dev, key))
    host.register_default_triton_levels = lambda dev, infer=0, train=0: calls.append(("triton", dev, infer, train))
    host.register_default_native_levels = lambda dev, infer=0, train=0: calls.append(("native", dev, infer, train))
    host.register_native_op_policy = lambda dev, fn: calls.append(("policy", dev, fn))

    dev_mod = types.ModuleType(triton_runtime._TRITON_DEVICE)
    dev_mod.register_triton_order_cap = lambda dev, caps: calls.append(("caps", dev))

    monkeypatch.setitem(__import__("sys").modules, triton_runtime._HOST, host)
    monkeypatch.setitem(__import__("sys").modules, triton_runtime._TRITON_DEVICE, dev_mod)
    try:
        receipt = triton_runtime.install("musa", "PrivateUse1")
        assert receipt["installed"] is True
        assert receipt["native_installed"] is True
        assert ("native", "musa", 1, 1) in calls
        assert ("policy", "musa", policy.allow_op) in calls
    finally:
        triton_runtime._INSTALLED.clear()


def test_sezm_plugin_mount_and_privateuse1_ops():
    """On MUSA with ``.so`` present, ``plugin.mount()`` binds all SEZM ops onto ``PrivateUse1``."""
    import deepmd_musa_ext.sezm as sezm
    from deepmd_musa_ext import plugin

    if not sezm.sezm_available():
        pytest.skip("Route C .so libraries not built/present in DP_SEZM_LIB_DIR")
    if not (hasattr(torch, "musa") and torch.musa.is_available()):
        pytest.skip("MUSA device not available")

    plugin.reset_for_tests()
    receipt = plugin.mount()
    assert receipt["mounted"] is True
    assert receipt["backend"] == "musa"

    expected_ops = {
        "sezm_so2_value_fwd",
        "sezm_so2_value_bwd",
        "sezm_so2_value_bwd2",
        "dpa4_grid_pair",
        "dpa4_grid_pair_backward",
        "dpa4_zonal_scatter",
        "dpa4_zonal_scatter_backward",
        "dpa4_flash_atten_fwd",
        "dpa4_flash_atten_bwd",
        "dpa4_flash_atten_bwd2",
        "dpa4_segment_softmax_fwd",
        "dpa4_segment_softmax_bwd",
        "dpa4_segment_softmax_bwd2",
        "dpa4_equiv_rmsnorm_fwd",
        "dpa4_equiv_rmsnorm_bwd",
        "dpa4_equiv_rmsnorm_bwd2",
    }
    assert expected_ops <= set(receipt["sezm_ops"])
    for op_name in expected_ops:
        assert hasattr(torch.ops.deepmd, op_name)

    assert torch.ops.deepmd.sezm_so2_value_supports_float64() is False

    # Preallocated workspace reuse check (zero lazy alloc during MUSAGraph capture)
    ptr1, sz1 = sezm.preallocate_workspace(1 << 20, device="musa:0")
    ptr2, sz2 = sezm.preallocate_workspace(512 << 10, device="musa:0")
    assert ptr1 == ptr2
    assert sz1 == sz2 >= (1 << 20)
