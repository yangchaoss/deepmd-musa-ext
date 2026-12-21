# SPDX-License-Identifier: LGPL-3.0-or-later
"""MUSA DPA4 Triton value-path installer and its kernel contracts."""

import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from deepmd_musa_ext import dpa4_so2_train, plugin


class SegmentBroadcastTests(unittest.TestCase):
    def test_matches_repeat_interleave_forward_and_adjoint(self):
        torch.manual_seed(0)
        n_seg, n_edge = 7, 23
        src = torch.randint(0, n_seg, (n_edge,), dtype=torch.int64)
        order = torch.argsort(src, stable=True)
        counts = torch.zeros(n_seg, dtype=torch.int64).scatter_add(
            0, src, torch.ones(n_edge, dtype=torch.int64)
        )
        row_ptr = torch.cat([counts.new_zeros(1), torch.cumsum(counts, 0)])
        weight = torch.randn(n_edge, 3, 4)
        gold = torch.randn(n_seg, 3, 4, requires_grad=True)
        got = gold.detach().clone().requires_grad_(True)

        seg = torch.repeat_interleave(
            torch.arange(n_seg), row_ptr[1:] - row_ptr[:-1]
        )
        ref = gold.new_zeros((n_edge, 3, 4)).index_copy(
            0, order, gold.index_select(0, seg)
        )
        out = dpa4_so2_train._musa_segment_broadcast(got, order, row_ptr)
        self.assertTrue(torch.allclose(out, ref))

        ref_grad = torch.autograd.grad((ref * weight).sum(), gold)[0]
        out_grad = torch.autograd.grad((out * weight).sum(), got)[0]
        self.assertTrue(torch.allclose(out_grad, ref_grad))

    def test_empty_segments_are_skipped(self):
        row_ptr = torch.tensor([0, 0, 2, 2, 3], dtype=torch.int64)
        order = torch.tensor([2, 0, 1], dtype=torch.int64)
        grad_out = torch.tensor([[10.0], [20.0], [30.0], [40.0]])
        out = dpa4_so2_train._musa_segment_broadcast(grad_out, order, row_ptr)
        seg = torch.repeat_interleave(
            torch.arange(4), row_ptr[1:] - row_ptr[:-1]
        )
        ref = grad_out.new_zeros((order.shape[0], 1)).index_copy(
            0, order, grad_out.index_select(0, seg)
        )
        self.assertTrue(torch.equal(out, ref))


class DeviceGateTests(unittest.TestCase):
    def test_gate_widens_musa_and_rejects_other_devices(self):
        gate = dpa4_so2_train._device_gate((torch.float32, torch.float16))
        musa = SimpleNamespace(device=SimpleNamespace(type="musa"), dtype=torch.float32)
        cuda = SimpleNamespace(device=SimpleNamespace(type="cuda"), dtype=torch.float16)
        cpu = SimpleNamespace(device=SimpleNamespace(type="cpu"), dtype=torch.float32)
        f64 = SimpleNamespace(device=SimpleNamespace(type="musa"), dtype=torch.float64)
        self.assertTrue(gate(musa))
        self.assertTrue(gate(cuda))
        self.assertFalse(gate(cpu))
        self.assertFalse(gate(f64))

    def test_gate_cover_is_the_full_seam(self):
        self.assertEqual(
            set(dpa4_so2_train._GATE_MODULES),
            {
                "flash_atten",
                "force_assembly",
                "gated_activation",
                "radial_mix",
                "segment_softmax",
                "so2_block_gemm",
                "so2_rotation",
                "so2_value_path",
                "wigner_monomials",
            },
        )

    def test_patch_kernel_modules_rewrites_every_gate(self):
        modules = {
            name: SimpleNamespace(_use_triton=lambda t: False)
            for name in dpa4_so2_train._GATE_MODULES
        }
        with patch.object(
            dpa4_so2_train.importlib,
            "import_module",
            side_effect=lambda name: modules[name.rsplit(".", 1)[-1]],
        ):
            patched = dpa4_so2_train._patch_kernel_modules(torch)
        self.assertEqual(set(patched), set(dpa4_so2_train._GATE_MODULES))
        f32 = SimpleNamespace(device=SimpleNamespace(type="musa"), dtype=torch.float32)
        for short in patched:
            self.assertTrue(modules[short]._use_triton(f32))
        f16 = SimpleNamespace(device=SimpleNamespace(type="musa"), dtype=torch.float16)
        self.assertFalse(modules["wigner_monomials"]._use_triton(f16))


class InstallerTests(unittest.TestCase):
    def setUp(self):
        dpa4_so2_train.reset_for_tests()
        self.addCleanup(dpa4_so2_train.reset_for_tests)
        keys = {*dpa4_so2_train._TRITON_DEFAULTS, *dpa4_so2_train._TRAIN_DEFAULTS}
        saved = {k: os.environ.get(k) for k in keys}

        def restore():
            for key, value in saved.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value

        self.addCleanup(restore)

    def test_missing_host_reports_reason_without_raising(self):
        with patch.object(
            dpa4_so2_train.importlib,
            "import_module",
            side_effect=ModuleNotFoundError("deepmd"),
        ):
            receipt = dpa4_so2_train.install()
        self.assertFalse(receipt["installed"])
        self.assertIn("deepmd", receipt["reason"])
        self.assertEqual(os.environ["DP_TRITON_TRAIN"], "1")
        self.assertNotIn("DP_CUDA_TRAIN", os.environ)

    def test_host_defaults_do_not_override_caller_values(self):
        os.environ["DP_TRITON_TRAIN"] = "0"
        with patch.object(
            dpa4_so2_train.importlib,
            "import_module",
            side_effect=ModuleNotFoundError("deepmd"),
        ):
            dpa4_so2_train.install()
        self.assertEqual(os.environ["DP_TRITON_TRAIN"], "0")
        self.assertNotIn("DP_CUDA_TRAIN", os.environ)

    def test_default_install_leaves_the_fused_value_path_unbound(self):
        fake = SimpleNamespace()

        def unexpected(*args, **kwargs):
            raise AssertionError("the fused value path must stay opt-in")

        with (
            patch.object(dpa4_so2_train, "_patch_kernel_modules", return_value=[]),
            patch.object(dpa4_so2_train, "_patch_descriptor", side_effect=unexpected),
            patch.object(
                dpa4_so2_train.importlib, "import_module", return_value=fake
            ),
        ):
            receipt = dpa4_so2_train.install()
        self.assertTrue(receipt["installed"])
        self.assertFalse(receipt["fused_value_train"])
        self.assertNotIn("DP_CUDA_TRAIN", os.environ)
        self.assertIs(fake._segment_broadcast_op, dpa4_so2_train._musa_segment_broadcast)

    def test_fused_value_train_binds_the_descriptor_and_selector(self):
        seen = []
        fake = SimpleNamespace()
        with (
            patch.object(dpa4_so2_train, "_patch_kernel_modules", return_value=[]),
            patch.object(dpa4_so2_train, "_patch_mixing_stack_logits") as logits,
            patch.object(
                dpa4_so2_train,
                "_patch_descriptor",
                side_effect=lambda vp: seen.append(vp) or ["descriptor"],
            ),
            patch.object(
                dpa4_so2_train.importlib, "import_module", return_value=fake
            ),
        ):
            receipt = dpa4_so2_train.install(enable_fused_value_train=True)
        self.assertTrue(receipt["fused_value_train"])
        self.assertEqual(os.environ["DP_CUDA_TRAIN"], "1")
        self.assertEqual(seen, [fake])
        logits.assert_called_once_with(fake)

    def test_mixing_stack_traversal_retains_logits(self):
        seen = {}

        def traversal(*args, **kwargs):
            seen.update(kwargs)
            return "ok"

        fake = SimpleNamespace(_stack_backward_traversal=traversal)
        dpa4_so2_train._patch_mixing_stack_logits(fake)
        self.assertEqual(fake._stack_backward_traversal("a", need_logit=False), "ok")
        self.assertTrue(seen["need_logit"])
        wrapped = fake._stack_backward_traversal
        dpa4_so2_train._patch_mixing_stack_logits(fake)
        self.assertIs(fake._stack_backward_traversal, wrapped)

    def test_full_wigner_forced_in_training_only(self):
        class Desc:
            training = True

            def _in_training_mode(self):
                return self.training

            def _build_full_wigner(self):
                return False

        dpa4_so2_train._patch_full_wigner(Desc)
        module = Desc()
        self.assertTrue(module._build_full_wigner())
        module.training = False
        self.assertFalse(module._build_full_wigner())

    def test_plugin_records_install_failure(self):
        with patch.object(
            dpa4_so2_train, "install", side_effect=RuntimeError("boom")
        ):
            receipt = {}
            plugin._install_dpa4_so2_train(receipt)
        self.assertFalse(receipt["dpa4_so2_train"]["installed"])
        self.assertIn("boom", receipt["dpa4_so2_train"]["reason"])
