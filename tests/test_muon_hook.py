# SPDX-License-Identifier: LGPL-3.0-or-later
"""Host ``HybridMuon`` rectangular-bucket routing onto the Route-3 general step.

The host optimizer and the Route-3 module are stubbed so the hook's routing
contract is checked without a MUSA runtime: a plain FP32 single-sample matrix on
``musa`` is served by ``apply_matrix_group`` and reproduced bit-for-bit by an
independently written eager reference, while every other bucket keeps the host
Newton-Schulz and is counted with its decline reason.
"""

import math
import sys
import unittest
from types import ModuleType, SimpleNamespace

import torch

from deepmd_musa_ext import muon_hook

_NS = (3.4445, -4.7750, 2.0315)


class _Device(SimpleNamespace):
    __hash__ = object.__hash__


_MUSA = _Device(type="musa")
_CUDA = _Device(type="cuda")


class _HostOptimizer:
    def __init__(self, weight_decay=0.0):
        self.calls = []
        self.param_groups = [{"params": [], "weight_decay": weight_decay, "lr": 1.0e-3}]

    def _process_merged_gram_buckets(
        self, *, gram_buckets, out_params, out_deltas, **kwargs
    ):
        self.calls.append(sorted(gram_buckets))
        for entries in gram_buckets.values():
            for entry, _update, _grad, _buffer in entries:
                out_params.append(entry["param"])


def _host_reference(update, parameter, damp, coeff):
    """Independently written NS5 delta for one Nesterov update."""
    with torch.no_grad():
        transposed = update.shape[0] > update.shape[1]
        wide = update.transpose(0, 1) if transposed else update
        # Flat Frobenius norm; ``detach`` keeps the recurrence out of any graph.
        norm = torch.linalg.vector_norm(wide.reshape(1, -1).detach(), dim=1).clamp_min(
            1.0e-7
        )
        orth = wide / norm
        for _ in range(5):
            gram = orth @ orth.transpose(0, 1)
            orth = (
                _NS[0] * orth
                + _NS[1] * (gram @ orth)
                + _NS[2] * (gram @ gram @ orth)
            )
        if transposed:
            orth = orth.transpose(0, 1)
        scale = coeff * math.sqrt(float(max(parameter.shape)))
        return orth * (scale * damp)


def _apply_matrix_group(
    updates, parameters, buffers, scores, lr_scales, decays, dampings, *args
):
    """Route-3 stand-in that asserts the hook's exact calling contract."""
    use_momentum, use_magma = args[-2], args[-1]
    assert buffers is None and scores is None, "hook must not re-damp the buffer"
    assert not use_momentum and not use_magma
    assert tuple(dampings) == (1.0,) * len(updates)
    for update, parameter, lr_scale in zip(updates, parameters, lr_scales):
        # Route 3 writes ``delta`` in place; it must not touch the parameter.
        assert lr_scale == 0.18 * math.sqrt(float(max(parameter.shape)))
        update.copy_(_host_reference(update, parameter, 1.0, 0.18))


class MuonHookTests(unittest.TestCase):
    def setUp(self):
        self.host = ModuleType("deepmd.pt.optimizer.hybrid_muon")
        self.host.HybridMuonOptimizer = type(
            "HybridMuonOptimizer", (_HostOptimizer,), {}
        )
        self.route3 = ModuleType("deepmd_musa_replay.hybridmuon_general")
        self.route3.apply_matrix_group = _apply_matrix_group
        self._patch(
            {
                "deepmd": ModuleType("deepmd"),
                "deepmd.pt": ModuleType("deepmd.pt"),
                "deepmd.pt.optimizer": ModuleType("deepmd.pt.optimizer"),
                "deepmd.pt.optimizer.hybrid_muon": self.host,
                "deepmd_musa_replay": ModuleType("deepmd_musa_replay"),
                "deepmd_musa_replay.hybridmuon_general": self.route3,
            }
        )

    def _patch(self, modules):
        saved = {name: sys.modules.get(name) for name in modules}
        sys.modules.update(modules)
        muon_hook.reset_for_tests()
        # Run after the module patch is undone, so reset restores the real class.
        self.addCleanup(muon_hook.reset_for_tests)

        def restore():
            for name, module in saved.items():
                if module is None:
                    sys.modules.pop(name, None)
                else:
                    sys.modules[name] = module

        self.addCleanup(restore)

    def _bucket(self, rows, cols, device=_MUSA, dtype=torch.float32, bs=1):
        parameter = torch.randn(rows, cols)
        update = torch.randn(rows, cols) * 0.1
        buffer = torch.randn(rows, cols) * 0.1
        score = torch.full((bs,), 0.5)
        entry = {"param": parameter, "batch_size": bs, "rows": rows, "cols": cols}
        key = (rows, cols, device, dtype)
        return key, [(entry, update, update.clone(), buffer)], score

    def _run(self, optimizer, key, entries, score, *, lr_adjust=-1.0, lr=1.0e-3):
        kwargs = dict(
            lr_adjust=lr_adjust,
            lr_adjust_coeff=0.18,
            magma_scales_map={id(entries[0][0]["param"]): score},
        )
        out_params, out_deltas = [], []
        optimizer._process_merged_gram_buckets(
            gram_buckets={key: entries},
            out_params=out_params,
            out_deltas=out_deltas,
            **kwargs,
        )
        # The host applies the returned delta as ``p -= lr * delta``.
        for param, delta in list(zip(out_params, out_deltas)):
            param.add_(delta, alpha=-float(lr))
        return out_params, out_deltas

    def test_plain_musa_matrix_is_reproduced_by_route3(self):
        receipt = {"hooks": []}
        self.assertTrue(muon_hook.install(receipt))
        self.assertIn("route3:hybridmuon_general_apply_step", receipt["hooks"])
        self.assertTrue(receipt["general_muon"])
        key, entries, score = self._bucket(70, 128)
        optimizer = self.host.HybridMuonOptimizer()
        optimizer.param_groups[0]["params"].append(entries[0][0]["param"])
        update = entries[0][1].clone()
        start = entries[0][0]["param"].clone()
        out_params, out_deltas = self._run(optimizer, key, entries, score)
        self.assertEqual(len(out_params), 1)
        self.assertEqual(optimizer.calls, [])
        # The host applies ``p -= lr * delta``, so Route 3 is handed no ``lr``.
        delta = _host_reference(update, start, 1.0, 0.18)
        torch.testing.assert_close(out_deltas[0], delta, atol=0, rtol=0)
        expected = start - 1.0e-3 * delta
        torch.testing.assert_close(
            entries[0][0]["param"], expected, atol=1.0e-6, rtol=1.0e-6
        )
        self.assertEqual(muon_hook.stats()["general_muon_calls"], 1)
        self.assertEqual(muon_hook.stats()["buckets_declined"], 0)

    def test_declined_buckets_keep_the_host_step(self):
        self.assertTrue(muon_hook.install())
        optimizer = self.host.HybridMuonOptimizer()
        cases = [
            (self._bucket(70, 128, device=_CUDA), {}),
            (self._bucket(70, 128, dtype=torch.float64), {}),
            (self._bucket(70, 128, bs=2), {}),
            (self._bucket(70, 128), {"lr_adjust": 0.995}),
        ]
        for index, ((key, entries, score), overrides) in enumerate(cases):
            self._run(optimizer, key, entries, score, **overrides)
            self.assertEqual(len(optimizer.calls), index + 1)
        stats = muon_hook.stats()
        self.assertEqual(stats["general_muon_calls"], 0)
        self.assertEqual(stats["buckets_declined"], len(cases))
        self.assertEqual(
            stats["decline_reasons"],
            {"device": 1, "dtype": 1, "batch": 1, "lr_adjust": 1},
        )

    def test_weight_decay_and_missing_magma_decline(self):
        self.assertTrue(muon_hook.install())
        optimizer = self.host.HybridMuonOptimizer(weight_decay=0.1)
        key, entries, score = self._bucket(70, 128)
        optimizer.param_groups[0]["params"].append(entries[0][0]["param"])
        self._run(optimizer, key, entries, score)
        key, entries, score = self._bucket(70, 128)
        optimizer._process_merged_gram_buckets(
            gram_buckets={key: entries},
            out_params=[],
            out_deltas=[],
            lr_adjust=-1.0,
            lr_adjust_coeff=0.18,
            magma_scales_map={},
        )
        stats = muon_hook.stats()
        self.assertEqual(stats["general_muon_calls"], 0)
        self.assertEqual(stats["decline_reasons"], {"weight_decay": 1, "magma": 1})

    def test_install_skips_when_route3_is_absent(self):
        sys.modules.pop("deepmd_musa_replay.hybridmuon_general")
        sys.modules["deepmd_musa_replay"].__dict__.pop("hybridmuon_general", None)
        self.assertFalse(muon_hook.install())
        self.assertIn("not installed", muon_hook.stats()["reason"])
        self.assertFalse(muon_hook.stats()["installed"])

    def test_install_is_idempotent(self):
        self.assertTrue(muon_hook.install())
        patched = self.host.HybridMuonOptimizer._process_merged_gram_buckets
        self.assertTrue(muon_hook.install())
        self.assertIs(
            self.host.HybridMuonOptimizer._process_merged_gram_buckets, patched
        )
        muon_hook.reset_for_tests()
        self.assertIs(
            self.host.HybridMuonOptimizer._process_merged_gram_buckets.__name__,
            "_process_merged_gram_buckets",
        )
        self.assertFalse(muon_hook.stats()["installed"])


if __name__ == "__main__":
    unittest.main()
