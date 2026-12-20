# SPDX-License-Identifier: LGPL-3.0-or-later
"""CPU tests independent of a GPU, its SDK and the host source checkout."""

import os
import subprocess
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from deepmd_musa_ext import device
from deepmd_musa_ext.runtime import workspace


class RuntimeTests(unittest.TestCase):
    def setUp(self):
        self.stream = SimpleNamespace(device="musa:0", musa_stream=2)
        self.free = 800
        self.capturing = False
        self.manager = workspace.WorkspaceManager("musa:0", budget_bytes=128, reserve_bytes=32)
        fake = SimpleNamespace(uint8="uint8", empty=lambda n, **kw: memoryview(bytearray(n)))
        for name, impl in [
            ("memory_info", lambda _: (self.free, 1024)),
            ("current_stream", lambda _: self.stream),
            ("is_current_stream_capturing", lambda: self.capturing),
            ("_torch", lambda: fake),
        ]:
            stub = patch.object(device, name, impl)
            stub.start()
            self.addCleanup(stub.stop)

    def test_deferred(self):
        subprocess.run(
            [sys.executable, "-S", "-c", """
import sys, types
from types import ModuleType
calls = []
for name in ['deepmd', 'deepmd.pt_expt', 'deepmd.pt_expt.utils', 'deepmd.pt_expt.accelerator']:
    sys.modules[name] = ModuleType(name)
sys.modules[name].register_provider = lambda *args, **kwargs: calls.append((args, kwargs))
import deepmd_musa_ext.bootstrap
assert len(calls)==1 and calls[0][0][:2] == ('device','musa')
assert calls[0][1]['api_version']==1
assert hasattr(calls[0][0][2](), 'resolve_device')
assert not {'torch', 'torch_musa', 'triton'}.intersection(sys.modules)
"""],
            check=True,
        )

    def test_deferred_engine(self):
        subprocess.run(
            [sys.executable, "-S", "-c", """
import sys
from types import ModuleType
calls = []
for name in ['deepmd', 'deepmd.pt_expt', 'deepmd.pt_expt.utils', 'deepmd.pt_expt.accelerator']:
    sys.modules[name] = ModuleType(name)
sys.modules[name].register_engine = lambda *args, **kwargs: calls.append((args, kwargs))
import deepmd_musa_ext.bootstrap
assert len(calls) == 2, calls
names = sorted(c[0][0] for c in calls)
assert names == ['fast_nano', 'musa_general'], names
for (name, factory), kwargs in calls:
    assert callable(factory)
    assert kwargs['api_version'] == 1
assert 'deepmd_musa_ext.nano.spi_engine' not in sys.modules
assert 'deepmd_musa_ext.dpa_adapter' not in sys.modules
assert not {'torch', 'torch_musa', 'triton'}.intersection(sys.modules)
"""],
            check=True,
        )

    def test_missing_spi(self):
        subprocess.run(
            [sys.executable, "-S", "-c", """
import sys, types
for name in ['deepmd', 'deepmd.pt_expt', 'deepmd.pt_expt.utils']:
    sys.modules[name] = types.ModuleType(name)
    sys.modules[name].__path__ = []
import deepmd_musa_ext.bootstrap
assert 'torch' not in sys.modules
"""],
            check=True,
        )

    def test_lazy_provider_delegates(self):
        provider = device.MusaDevice()
        with patch.object(workspace, "get_workspace", return_value=self.manager) as get:
            pool = provider.get_workspace("musa:0", budget_bytes=128, reserve_bytes=32)
            self.assertIs(pool, self.manager)
            get.assert_called_once_with("musa:0", budget_bytes=128, reserve_bytes=32)
        api = SimpleNamespace(musa=SimpleNamespace(stream=lambda stream: stream))
        with patch.object(device, "_torch", return_value=api):
            self.assertIs(provider.stream(self.stream), self.stream)

    def test_rank(self):
        for rank in (-1, True, 2.5):
            with self.assertRaises(ValueError):
                device.bind_device(rank)

    def test_scope(self):
        w = self.manager
        with w.acquire("a", 96) as a:
            self.assertEqual(len(a), 96)
            with w.acquire("a", 64) as b:
                self.assertIsNone(b)
            with w.acquire("b", 64) as b:
                self.assertIsNone(b)
            w.clear()
            self.assertEqual(w.stats()["busy"], 1)
        with w.acquire("a", 64) as c:
            self.assertIs(a.obj, c.obj)
        with w.acquire("b", 64) as b:
            self.assertEqual(w.stats()["evictions"], 1)
            self.assertEqual(w.stats()["bytes"], 64)
        self.assertTrue(w.reserve("graph", 128))
        self.assertFalse(w.reserve("other", 1))
        with self.assertRaises(ValueError):
            w.reserve("graph", 1)
        w.clear()
        self.assertEqual(w.stats()["external_bytes"], 128)
        w.release("graph")
        self.assertEqual(w.stats()["bytes"], 0)

    def test_failure(self):
        w = self.manager
        with self.assertRaises(ArithmeticError), w.acquire("a", 96):
            raise ArithmeticError()
        self.assertFalse(w.stats()["busy"])
        with patch.object(device, "memory_info", return_value=None):
            self.assertFalse(w.reserve("cache", 10))
        with patch.object(device, "memory_info", side_effect=RuntimeError("device error")):
            with self.assertRaises(RuntimeError):
                w.reserve("cache", 10)
        with patch.object(os, "getpid", return_value=-1):
            with self.assertRaises(RuntimeError):
                w.clear()

    def test_capture_refuses_hot_and_cold_loans(self):
        w = self.manager
        with w.acquire("hot", 32) as original:
            self.assertIsNotNone(original)
        self.capturing = True
        for key in ("hot", "cold"):
            with w.acquire(key, 32) as scratch:
                self.assertIsNone(scratch)
        self.assertEqual(w.stats()["hits"], 0)
        self.assertEqual(w.stats()["slots"], 1)
        self.assertEqual(w.stats()["refusals"], 2)

    def test_unknown_capture_state_refuses_loan(self):
        with patch.object(device, "is_current_stream_capturing", return_value=None):
            with self.manager.acquire("cold", 32) as scratch:
                self.assertIsNone(scratch)
        self.assertEqual(self.manager.stats()["slots"], 0)

    def test_hysteresis_and_streams(self):
        w = self.manager
        self.free = 50
        self.assertFalse(w.reserve("x", 32))
        self.free = 65
        self.assertFalse(w.reserve("x", 32))
        self.free = 91
        self.assertTrue(w.reserve("x", 32))
        w.release("x")
        with w.acquire("a", 32) as a:
            self.stream = SimpleNamespace(device="musa:0", musa_stream=3)
            with w.acquire("a", 32) as b:
                self.assertIsNot(a.obj, b.obj)
        with self.assertRaises(ValueError), w.acquire(
            "a", 32, stream=SimpleNamespace(device="musa:0", musa_stream=7)
        ):
            pass
        self.assertEqual(w.stats()["slots"], 2)


if __name__ == "__main__":
    unittest.main()
