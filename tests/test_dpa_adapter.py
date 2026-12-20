# SPDX-License-Identifier: LGPL-3.0-or-later
"""DPA4/DPA4C dispatch: silent Nano fast path and fail-closed general path."""

import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from deepmd_musa_ext import dpa_adapter
from deepmd_musa_ext.dpa_adapter import GENERAL, NANO, REFUSE, DPAAdapter, looks_like_dpa


class _NanoStub:
    """Stand-in for ``FastNanoEngine`` that admits only the Nano request."""

    def __init__(self):
        self.receipt = {
            "engine": "fast_nano",
            "steps": 0,
            "atoms": 0,
            "folded_steps": 0,
            "supports_checked": 0,
            "supports_refused": 0,
            "refusal_reasons": {},
        }
        self.steps = []

    def supports(self, request):
        self.receipt["supports_checked"] += 1
        admitted = bool(getattr(request, "is_nano", False))
        if not admitted:
            self.receipt["supports_refused"] += 1
        return admitted

    def train_step(self, request):
        self.receipt["steps"] += 1
        self.receipt["atoms"] += 10
        self.receipt["folded_steps"] += 1
        self.steps.append(request)
        return "NANO-RESULT"


class _GeneralStub:
    def __init__(self, admit=True):
        self.admit = admit
        self.steps = []

    def supports(self, request):
        return self.admit

    def train_step(self, request):
        self.steps.append(request)
        return "GENERAL-RESULT"


def _dpa_request(*, nano=False, params=None, inputs=None, labels=None, optimizer="HybridMuon"):
    return SimpleNamespace(
        optimizer_name=optimizer,
        parameters=params if params is not None else {"model.descriptor.pair_film.w": object()},
        inputs=inputs if inputs is not None else {"coord": object(), "atype": object()},
        labels=labels if labels is not None else {"energy": object()},
        is_nano=nano,
    )


class ClassifyTests(unittest.TestCase):
    def test_dpa_request_is_recognized(self):
        self.assertTrue(looks_like_dpa(_dpa_request()))

    def test_non_dpa_shapes_are_rejected(self):
        self.assertFalse(looks_like_dpa(_dpa_request(params={"other.weight": object()})))
        self.assertFalse(looks_like_dpa(_dpa_request(inputs={})))
        self.assertFalse(looks_like_dpa(_dpa_request(optimizer="")))
        self.assertFalse(looks_like_dpa(SimpleNamespace()))


class DPAAdapterTests(unittest.TestCase):
    def _adapter(self, *, nano=None, general=..., nano_error=False):
        if nano_error:
            factory = lambda: (_ for _ in ()).throw(RuntimeError("no fused build"))  # noqa: E731
        else:
            stub = _NanoStub() if nano is None else nano
            factory = lambda: stub  # noqa: E731
        return DPAAdapter(nano_factory=factory, general_backend=general)

    def test_nano_request_hits_the_silent_fast_path(self):
        nano = _NanoStub()
        general = _GeneralStub()
        adapter = self._adapter(nano=nano, general=general)
        request = _dpa_request(nano=True)
        self.assertTrue(adapter.supports(request))
        self.assertEqual(adapter.receipt["dispatch"][NANO], 1)
        self.assertEqual(adapter.train_step(request), "NANO-RESULT")
        self.assertEqual(general.steps, [])
        self.assertEqual(adapter.receipt["steps"], 1)
        self.assertEqual(adapter.receipt["atoms"], 10)
        self.assertEqual(adapter.receipt["fast_path"], "dpa4c_nano_stage2_fused")
        self.assertEqual(adapter.receipt["engine"], "musa_general")

    def test_general_request_uses_backend_when_installed(self):
        nano = _NanoStub()
        general = _GeneralStub()
        adapter = self._adapter(nano=nano, general=general)
        request = _dpa_request(nano=False)
        self.assertTrue(adapter.supports(request))
        self.assertEqual(adapter.receipt["dispatch"][GENERAL], 1)
        self.assertEqual(adapter.train_step(request), "GENERAL-RESULT")
        self.assertEqual(general.steps, [request])

    def test_general_request_fails_closed_without_a_backend(self):
        adapter = self._adapter(nano=None, general=None)
        request = _dpa_request(nano=False)
        with patch.object(dpa_adapter, "resolve_general_backend", return_value=None):
            self.assertFalse(adapter.supports(request))
        self.assertEqual(adapter.receipt["dispatch"][REFUSE], 1)
        self.assertIn("general DPA backend unavailable", adapter.failure_reason())
        with self.assertRaises(RuntimeError):
            adapter.train_step(request)

    def test_general_request_refused_when_backend_declines(self):
        adapter = self._adapter(nano=None, general=_GeneralStub(admit=False))
        self.assertFalse(adapter.supports(_dpa_request(nano=False)))
        self.assertIn("refused the request", adapter.failure_reason())

    def test_non_dpa_request_is_refused(self):
        adapter = self._adapter(nano=None, general=_GeneralStub())
        self.assertFalse(adapter.supports(_dpa_request(params={"other.weight": object()})))
        self.assertIn("not a DPA4/DPA4C", adapter.failure_reason())

    def test_nano_layout_without_a_build_is_fail_closed(self):
        adapter = self._adapter(nano_error=True, general=None)
        with patch.object(dpa_adapter, "resolve_general_backend", return_value=None):
            self.assertFalse(adapter.supports(_dpa_request(nano=True)))
        self.assertEqual(adapter.receipt["nano_unavailable"], "RuntimeError: no fused build")
        self.assertIn("general DPA backend unavailable", adapter.failure_reason())

    def test_default_factory_is_the_lazy_fast_nano_engine(self):
        adapter = DPAAdapter()
        self.assertIsNone(adapter._nano)
        self.assertTrue(callable(adapter._nano_factory))
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            fused = root / "fused"
            hybrid = root / "hybrid"
            fused.mkdir()
            hybrid.mkdir()
            for name in ("libdpa4c_train.so", "dpa4c_train_kernels.mubin"):
                (fused / name).write_bytes(b"")
            for name in ("hybridmuon_ns5.mubin", "libmusa_driver_bridge.so"):
                (hybrid / name).write_bytes(b"")
            env = patch.dict(
                os.environ,
                {"DP_MUSA_FUSED_BUILD": str(fused), "DP_MUSA_HYBRIDMUON_BUILD": str(hybrid)},
            )
            env.start()
            self.addCleanup(env.stop)
            delegate = adapter._nano_delegate()
        self.assertEqual(delegate.receipt["engine"], "fast_nano")


if __name__ == "__main__":
    unittest.main()
