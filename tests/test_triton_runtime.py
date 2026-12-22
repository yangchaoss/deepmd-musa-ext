# SPDX-License-Identifier: LGPL-3.0-or-later
"""MUSA Triton runtime defaults, host contract, and old-host fail-closed."""

import os
import sys
import types
import unittest
from unittest.mock import patch

from deepmd_musa_ext import triton_runtime


class _Host(types.ModuleType):
    """Stand-in for ``deepmd.pt_expt.kernels.utils`` with the full contract."""

    def __init__(self, calls):
        super().__init__(triton_runtime._HOST)
        self.calls = calls

    def register_dispatch_key(self, device_type, dispatch_key):
        self.calls.append(("dispatch_key", device_type, dispatch_key))

    def register_default_triton_levels(self, device_type, *, infer=0, train=0):
        self.calls.append(("levels", device_type, infer, train))


class _TritonDevice(types.ModuleType):
    """Stand-in for ``deepmd.pt_expt.kernels.triton.device``."""

    def __init__(self, calls):
        super().__init__(triton_runtime._TRITON_DEVICE)
        self.calls = calls

    def register_triton_order_cap(self, device_type, caps):
        self.calls.append(("order_caps", device_type, caps))


class TritonRuntimeTests(unittest.TestCase):
    def setUp(self):
        triton_runtime._INSTALLED.clear()
        self.addCleanup(triton_runtime._INSTALLED.clear)

    def _install(self, host, dev=None):
        if dev is None:
            dev = _TritonDevice(host.calls)
        with patch.object(triton_runtime, "_load_host", return_value=(host, dev, "")):
            return triton_runtime.install("musa", "PrivateUse1")

    def test_zero_env_registers_dispatch_key_and_levels_once(self):
        before = {name for name in os.environ if name.startswith(("DP_TRITON", "TRITON_F32"))}
        calls = []
        host = _Host(calls)
        first = self._install(host)
        second = self._install(host)
        self.assertTrue(first["installed"])
        self.assertEqual(first["dispatch_key"], "PrivateUse1")
        self.assertEqual(first["infer"], 0)
        self.assertEqual(first["train"], 0)
        self.assertEqual(
            calls,
            [
                ("dispatch_key", "musa", "PrivateUse1"),
                ("levels", "musa", 0, 0),
                ("order_caps", "musa", triton_runtime.MUSA_ORDER_CAPS),
            ],
        )
        self.assertEqual(second, first)
        self.assertEqual(
            before, {name for name in os.environ if name.startswith(("DP_TRITON", "TRITON_F32"))}
        )

    def test_missing_contract_fails_closed(self):
        module = types.ModuleType(triton_runtime._HOST)
        with patch.dict(sys.modules, {triton_runtime._HOST: module}):
            receipt = triton_runtime.install("musa", "PrivateUse1")
        self.assertFalse(receipt["installed"])
        self.assertIn("register_dispatch_key", receipt["reason"])
        self.assertIsNone(receipt["infer"])
        self.assertIsNone(receipt["train"])

    def test_missing_order_cap_fails_closed(self):
        host = _Host([])
        dev = types.ModuleType(triton_runtime._TRITON_DEVICE)
        with patch.dict(
            sys.modules, {triton_runtime._HOST: host, triton_runtime._TRITON_DEVICE: dev}
        ):
            receipt = triton_runtime.install("musa", "PrivateUse1")
        self.assertFalse(receipt["installed"])
        self.assertIn("register_triton_order_cap", receipt["reason"])

    def test_absent_host_module_fails_closed(self):
        with patch("importlib.import_module", side_effect=ModuleNotFoundError("deepmd")):
            receipt = triton_runtime.install("musa", "PrivateUse1")
        self.assertFalse(receipt["installed"])
        self.assertIn("unavailable", receipt["reason"])

    def test_host_rejection_fails_closed(self):
        class _Rejecting(_Host):
            def register_default_triton_levels(self, device_type, *, infer=0, train=0):
                raise ValueError("unsupported level")

        receipt = self._install(_Rejecting([]))
        self.assertFalse(receipt["installed"])
        self.assertIn("ValueError", receipt["reason"])


if __name__ == "__main__":
    unittest.main()
