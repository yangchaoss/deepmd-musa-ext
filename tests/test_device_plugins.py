# SPDX-License-Identifier: LGPL-3.0-or-later
"""Zero-environment-variable device-plugin mount and its fail-closed modes."""

import os
import subprocess
import sys
import unittest
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

from deepmd_musa_ext import plugin


class _FakeMusa:
    def __init__(self):
        self._current = None
        self.set_calls = []

    def set_device(self, rank):
        self.set_calls.append(rank)
        self._current = rank

    def current_device(self):
        return self._current

    def device_count(self):
        return 1


class _FakeTorch:
    def __init__(self):
        self.musa = _FakeMusa()
        self._C = SimpleNamespace(
            _dispatch_key_for_device=lambda name: "PrivateUse1",
            _get_privateuse1_backend_name=lambda: "musa",
        )
        self.library = SimpleNamespace(Library=self._library)
        self.device = lambda spec: SimpleNamespace(type="musa", index=spec)

    libraries = []

    def _library(self, namespace, kind, dispatch):
        handle = SimpleNamespace(namespace=namespace, kind=kind, dispatch=dispatch, impls=[])
        handle.impl = lambda name, fn, key: handle.impls.append((name, fn, key))
        self.libraries.append(handle)
        return handle


class MountTests(unittest.TestCase):
    def setUp(self):
        plugin.reset_for_tests()
        self.addCleanup(plugin.reset_for_tests)
        self.addCleanup(lambda: os.environ.pop(plugin.PROVIDER_ENV, None))
        self.addCleanup(lambda: os.environ.pop("LOCAL_RANK", None))
        self.addCleanup(lambda: os.environ.pop("DEVICE", None))

    def test_auto_without_runtime_is_a_clean_noop(self):
        with patch.object(plugin, "_find_musa", return_value=False):
            result = plugin.mount()
        self.assertFalse(result["mounted"])
        self.assertEqual(result["backend"], "none")
        self.assertEqual(result["requested"], "auto")
        self.assertEqual(result["reason"], "torch_musa is not installed")

    def test_auto_with_runtime_binds_exactly_once(self):
        calls = []

        def bind(receipt):
            calls.append(dict(receipt))
            receipt.update(device="musa:0", dispatch_key="PrivateUse1", privateuse1="musa")

        with patch.object(plugin, "_find_musa", return_value=True), patch.object(
            plugin, "_bind_musa", side_effect=bind
        ):
            first = plugin.mount()
            second = plugin.mount()
        self.assertEqual(len(calls), 1)
        self.assertTrue(first["mounted"])
        self.assertEqual(first["backend"], "musa")
        self.assertIsNot(second, first)

    def test_explicit_off_opts_out_even_with_runtime(self):
        os.environ[plugin.PROVIDER_ENV] = "off"
        bind = []
        with patch.object(plugin, "_find_musa", return_value=True), patch.object(
            plugin, "_bind_musa", side_effect=lambda r: bind.append(1)
        ):
            result = plugin.mount()
        self.assertEqual(bind, [])
        self.assertFalse(result["mounted"])
        self.assertIn("opts out", result["reason"])

    def test_explicit_musa_without_runtime_fails_closed(self):
        os.environ[plugin.PROVIDER_ENV] = "musa"
        with patch.object(plugin, "_find_musa", return_value=False):
            with self.assertRaises(RuntimeError):
                plugin.mount()
            # The failed bind is not marked complete, so a retry still fails closed.
            self.assertFalse(plugin.receipt()["mounted"])
            with self.assertRaises(RuntimeError):
                plugin.mount()

    def test_bind_binds_device_operators_and_export(self):
        torch = _FakeTorch()
        torch.libraries.clear()
        receipt = {"hooks": []}
        with patch.object(plugin, "_import_torch_musa", return_value=torch), patch.object(
            plugin, "_bind_export_adapters", side_effect=lambda r: r.update(export_adapters=[])
        ), patch.object(
            plugin,
            "_publish_host_device",
            side_effect=lambda t, n, r: r.update(host_device="musa:0"),
        ), patch.object(
            plugin,
            "_install_triton_runtime",
            side_effect=lambda r: r.update(triton_runtime={"installed": False}),
        ), patch.object(
            plugin,
            "_bind_route3_operators",
            side_effect=lambda r, lib=None: r.update(route3_modules=[]),
        ), patch.object(
            plugin,
            "_bind_sezm_operators",
            side_effect=lambda r, lib=None: r.update(sezm_ops=[]),
        ):
            plugin._bind_musa(receipt)
        self.assertEqual(torch.musa.set_calls, [0])
        self.assertEqual(receipt["dispatch_key"], "PrivateUse1")
        self.assertEqual(receipt["privateuse1"], "musa")
        self.assertIn("torch.library:deepmd@PrivateUse1", receipt["hooks"])
        self.assertEqual(len(torch.libraries), 1)
        self.assertEqual(torch.libraries[0].namespace, "deepmd")
        self.assertEqual(torch.libraries[0].dispatch, "PrivateUse1")
        self.assertEqual(receipt["host_device"], "musa:0")

    def test_local_rank_rejects_invalid_values(self):
        for raw in ("-1", "2.5", "x"):
            os.environ["LOCAL_RANK"] = raw
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                plugin._local_rank()
        os.environ["LOCAL_RANK"] = "3"
        self.assertEqual(plugin._local_rank(), 3)
        del os.environ["LOCAL_RANK"]
        self.assertEqual(plugin._local_rank(), 0)

    def test_reentrant_mount_is_noop(self):
        calls = 0

        def _fake_bind(receipt):
            nonlocal calls
            calls += 1
            plugin.mount()
            receipt["hooks"].append("reentrant_ok")

        with patch.object(plugin, "_find_musa", return_value=True), patch.object(
            plugin, "_bind_musa", side_effect=_fake_bind
        ):
            res = plugin.mount()
        self.assertTrue(res["mounted"])
        self.assertEqual(calls, 1)
        self.assertEqual(res["hooks"], ["reentrant_ok"])

    def test_publish_host_device_fills_cpu_default(self):
        env_module = ModuleType("deepmd.pt_expt.utils.env")
        env_module.DEVICE = SimpleNamespace(type="cpu")
        torch = SimpleNamespace(device=lambda spec: SimpleNamespace(type="musa", index=0))
        with patch.dict(
            sys.modules,
            {
                "deepmd": ModuleType("deepmd"),
                "deepmd.pt_expt": ModuleType("deepmd.pt_expt"),
                "deepmd.pt_expt.utils": ModuleType("deepmd.pt_expt.utils"),
                "deepmd.pt_expt.utils.env": env_module,
            },
        ):
            plugin._publish_host_device(torch, 0, {})
        self.assertEqual(env_module.DEVICE.type, "musa")
        self.assertEqual(env_module.DEVICE.index, 0)

    def test_mount_never_imports_torch_without_a_runtime(self):
        code = """
import sys
from deepmd_musa_ext import plugin
assert plugin.mount()["mounted"] is False
assert 'torch' not in sys.modules and 'torch_musa' not in sys.modules
"""
        subprocess.run([sys.executable, "-S", "-c", code], check=True)


class _FakeLibrary:
    """Minimal ``torch.library.Library`` stand-in that rejects a double bind."""

    def __init__(self):
        self.impls = []

    def impl(self, name, fn, dispatch):
        if any(bound == name for bound, _, _ in self.impls):
            raise RuntimeError(f"{name}: already registered")
        self.impls.append((name, fn, dispatch))


def _impl(*args, **kwargs):
    return None


class Route3BindingTests(unittest.TestCase):
    def setUp(self):
        plugin.reset_for_tests()
        self.addCleanup(plugin.reset_for_tests)

    def test_operator_namespace_returns_the_single_privateuse1_library(self):
        torch = _FakeTorch()
        torch.libraries.clear()
        library = plugin._bind_operator_namespace(torch, {"hooks": []})
        self.assertIs(library, torch.libraries[0])
        self.assertEqual(library.namespace, "deepmd")
        self.assertEqual(library.kind, "IMPL")
        self.assertEqual(library.dispatch, "PrivateUse1")

    def test_route3_modules_bind_each_operator_exactly_once(self):
        table_a = {"hybridmuon_ns5_step": _impl, "v22_build_graph": _impl}
        table_b = {"hybridmuon_ns5_step": _impl, "segment_reduce_csr": _impl}
        musa_ops = ModuleType("musa_ops")
        musa_ops.register_deepmd_ops = lambda library=None: dict(table_a)
        replay = ModuleType("deepmd_musa_replay")
        replay.register_deepmd_ops = lambda library=None: dict(table_b)
        library = _FakeLibrary()
        receipt = {}
        with patch.dict(sys.modules, {"musa_ops": musa_ops, "deepmd_musa_replay": replay}):
            plugin._bind_route3_operators(receipt, library)
        self.assertEqual(receipt["route3_modules"], ["musa_ops", "deepmd_musa_replay"])
        self.assertEqual(
            receipt["route3_ops"],
            ["hybridmuon_ns5_step", "segment_reduce_csr", "v22_build_graph"],
        )
        self.assertEqual(len(library.impls), 3)
        names = [bound for bound, _, _ in library.impls]
        self.assertEqual(names.count("hybridmuon_ns5_step"), 1)
        self.assertEqual({dispatch for _, _, dispatch in library.impls}, {"PrivateUse1"})

    def test_graph_fitting_schema_fallback_and_registration(self):
        names = ("graph_fitting", "graph_fitting_backward", "graph_fitting_energy_gradient")
        table = {name: _impl for name in names}
        replay = ModuleType("deepmd_musa_replay")
        replay.register_deepmd_ops = lambda library=None: table
        musa_ops = ModuleType("musa_ops")
        fitting = ModuleType("deepmd.pt_expt.kernels.graph_fitting")
        deepmd = ModuleType("deepmd")
        pt_expt = ModuleType("deepmd.pt_expt")
        kernels = ModuleType("deepmd.pt_expt.kernels")
        kernels.graph_fitting = fitting
        fitting.ensure_schemas = lambda: True
        fitting.ensure_registered = lambda: setattr(fitting, "registered", True)
        fitting.op_available = lambda: all(
            name in {bound for bound, _, key in torch.libraries[0].impls if key == "PrivateUse1"}
            for name in names
        )
        torch = _FakeTorch()
        torch.libraries.clear()
        receipt = {"hooks": []}
        with patch.dict(sys.modules, {"musa_ops": musa_ops, "deepmd_musa_replay": replay,
                                     "deepmd": deepmd, "deepmd.pt_expt": pt_expt,
                                     "deepmd.pt_expt.kernels": kernels,
                                     "deepmd.pt_expt.kernels.graph_fitting": fitting}), \
             patch.object(plugin, "_schema_missing", return_value=True), \
             patch.object(plugin, "_import_torch_musa", return_value=torch), \
             patch.object(plugin, "_publish_host_device", side_effect=lambda t, n, r: None), \
             patch.object(plugin, "_install_triton_runtime", side_effect=lambda r: None), \
             patch.object(plugin, "_bind_sezm_operators", side_effect=lambda r, lib=None: None), \
             patch.object(plugin, "_bind_export_adapters", side_effect=lambda r: None):
            plugin._bind_musa(receipt)
        self.assertTrue(receipt["graph_fitting_schemas_defined"])
        self.assertTrue(receipt["graph_fitting_registered"])
        self.assertTrue(fitting.registered)
        self.assertTrue(fitting.op_available())
        self.assertEqual(len(plugin._LIBRARIES), 1)
        self.assertEqual({name for name, _, _ in torch.libraries[0].impls}, set(names))

    def test_graph_fitting_missing_schema_fallback_fails_closed(self):
        replay = ModuleType("deepmd_musa_replay")
        names = ("graph_fitting", "graph_fitting_backward", "graph_fitting_energy_gradient")
        replay.register_deepmd_ops = lambda library=None: {name: _impl for name in names}
        fitting = ModuleType("deepmd.pt_expt.kernels.graph_fitting")
        musa_ops = ModuleType("musa_ops")
        library = _FakeLibrary()
        receipt = {}
        with patch.dict(sys.modules, {"musa_ops": musa_ops, "deepmd_musa_replay": replay,
                                     "deepmd.pt_expt.kernels.graph_fitting": fitting}), \
             patch.object(plugin, "_schema_missing", return_value=True):
            with self.assertWarnsRegex(UserWarning, "schema fallback unavailable"):
                plugin._bind_route3_operators(receipt, library)
        self.assertFalse(receipt["graph_fitting_schemas_defined"])
        self.assertFalse(set(names) & set(receipt["route3_ops"]))
        self.assertEqual(library.impls, [])

    def test_incomplete_graph_fitting_table_skips_schema_fallback(self):
        replay = ModuleType("deepmd_musa_replay")
        replay.register_deepmd_ops = lambda library=None: {"graph_fitting": _impl}
        musa_ops = ModuleType("musa_ops")
        library = _FakeLibrary()
        receipt = {}
        with patch.dict(sys.modules, {"musa_ops": musa_ops, "deepmd_musa_replay": replay}), \
             patch.object(plugin, "_schema_missing", side_effect=AssertionError("unexpected")):
            plugin._bind_route3_operators(receipt, library)
        self.assertFalse(receipt["graph_fitting_schemas_defined"])
        self.assertEqual(receipt["route3_ops"], ["graph_fitting"])


class OldHostTests(unittest.TestCase):
    def setUp(self):
        plugin.reset_for_tests()
        self.addCleanup(plugin.reset_for_tests)
        self.addCleanup(lambda: os.environ.pop("LOCAL_RANK", None))

    def test_mount_on_old_host_skips_triton_runtime_without_import_error(self):
        torch = _FakeTorch()
        torch.libraries.clear()
        old_host = ModuleType("deepmd.pt_expt.kernels.utils")
        with patch.object(plugin, "_find_musa", return_value=True), patch.object(
            plugin, "_import_torch_musa", return_value=torch
        ), patch.object(
            plugin, "_bind_route3_operators", side_effect=lambda r, lib=None: None
        ), patch.object(
            plugin, "_bind_sezm_operators", side_effect=lambda r, lib=None: r.update(sezm_ops=[])
        ), patch.object(
            plugin, "_bind_export_adapters", side_effect=lambda r: r.update(export_adapters=[])
        ), patch.object(
            plugin,
            "_publish_host_device",
            side_effect=lambda t, n, r: r.update(host_device="musa:0"),
        ), patch.dict(sys.modules, {"deepmd.pt_expt.kernels.utils": old_host}):
            result = plugin.mount()
        self.assertTrue(result["mounted"])
        runtime = result["triton_runtime"]
        self.assertFalse(runtime["installed"])
        self.assertIn("register_dispatch_key", runtime["reason"])
        self.assertEqual(runtime["dispatch_key"], "PrivateUse1")


if __name__ == "__main__":
    unittest.main()
