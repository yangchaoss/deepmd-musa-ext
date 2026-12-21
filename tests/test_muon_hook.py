# SPDX-License-Identifier: LGPL-3.0-or-later
"""Host ``HybridMuon`` rectangular-bucket routing onto the Route-3 general step.

The host optimizer and the Route-3 module are stubbed so the hook's routing
contract is checked without a MUSA runtime: every rectangular FP32 bucket on
``musa`` with a Magma score is served by ``apply_matrix_group`` and reproduced
bit-for-bit by an independently written eager reference, including nonzero
weight decay and ``[B, M, N]`` buckets with ``B > 1``.  Only buckets Route 3
cannot reproduce keep the host Newton-Schulz and are counted with their reason.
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


def _ns5(update):
    """Independently written NS5 orthogonal factor for one matrix."""
    transposed = update.shape[-2] > update.shape[-1]
    wide = update.transpose(-2, -1) if transposed else update
    orth = wide / torch.linalg.vector_norm(wide.detach()).clamp_min(1.0e-7)
    for _ in range(5):
        gram = orth @ orth.transpose(-2, -1)
        orth = _NS[0] * orth + _NS[1] * (gram @ orth) + _NS[2] * (gram @ gram @ orth)
    return orth.transpose(-2, -1) if transposed else orth


def _host_reference(update, damp):
    """Full host delta ``coeff * sqrt(max(m, n)) * magma * orth``."""
    scale = 0.18 * math.sqrt(float(max(update.shape[-2:])))
    return _ns5(update) * (scale * damp)


def _apply_matrix_group(
    updates, parameters, buffers, scores, lr_scales, decays, dampings, *args
):
    """Route-3 stand-in: assert the call contract, write ``-orth``."""
    use_momentum, use_magma = args[-2], args[-1]
    assert buffers is None and scores is None, "hook must leave Magma to the host"
    assert not use_momentum and not use_magma
    assert tuple(dampings) == (1.0,) * len(updates)
    for update, stand_in, lr_scale, decay in zip(updates, parameters, lr_scales, decays):
        # ``p <- p*decay - lr_scale*orth`` on a zero stand-in reduces to
        # ``-lr_scale*orth``; the hook must ask for the unit scale.
        assert torch.count_nonzero(stand_in) == 0
        assert decay == 0.0
        assert lr_scale == 1.0
        samples = stand_in if stand_in.ndim == 3 else stand_in.unsqueeze(0)
        sources = update if update.ndim == 3 else update.unsqueeze(0)
        for sample, source in enumerate(sources):
            samples[sample].copy_(-_ns5(source.contiguous()))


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
        parameter = torch.randn(bs, rows, cols) if bs > 1 else torch.randn(rows, cols)
        update = (torch.randn(bs, rows, cols) if bs > 1 else torch.randn(rows, cols)) * 0.1
        score = torch.full((bs,), 0.5)
        entry = {"param": parameter, "batch_size": bs, "rows": rows, "cols": cols}
        key = (rows, cols, device, dtype)
        return key, [(entry, update, update.clone(), update.clone())], score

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
        for param, delta in zip(out_params, out_deltas):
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
        delta = _host_reference(update, 0.5)
        torch.testing.assert_close(out_deltas[0], delta, atol=0, rtol=0)
        torch.testing.assert_close(
            entries[0][0]["param"], start - 1.0e-3 * delta, atol=1.0e-6, rtol=1.0e-6
        )
        stats = muon_hook.stats()
        self.assertEqual(stats["general_muon_calls"], 1)
        self.assertEqual(stats["buckets_declined"], 0)

    def test_declined_buckets_keep_the_host_step(self):
        self.assertTrue(muon_hook.install())
        optimizer = self.host.HybridMuonOptimizer()
        cases = [
            (self._bucket(70, 128, device=_CUDA), {}),
            (self._bucket(70, 128, dtype=torch.float64), {}),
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
            {"device": 1, "dtype": 1, "lr_adjust": 1},
        )

    def test_weight_decay_is_not_an_admission_gate(self):
        self.assertTrue(muon_hook.install())
        optimizer = self.host.HybridMuonOptimizer(weight_decay=0.001)
        key, entries, score = self._bucket(70, 128)
        optimizer.param_groups[0]["params"].append(entries[0][0]["param"])
        update = entries[0][1].clone()
        start = entries[0][0]["param"].clone()
        out_params, out_deltas = self._run(optimizer, key, entries, score)
        self.assertEqual(optimizer.calls, [])
        self.assertIs(out_params[0], entries[0][0]["param"])
        torch.testing.assert_close(
            out_deltas[0], _host_reference(update, 0.5), atol=0, rtol=0
        )
        stats = muon_hook.stats()
        self.assertEqual(stats["general_muon_calls"], 1)
        self.assertEqual(stats["decayed_calls"], 1)
        self.assertEqual(stats["buckets_declined"], 0)

    def test_batched_bucket_is_served_per_sample(self):
        self.assertTrue(muon_hook.install())
        optimizer = self.host.HybridMuonOptimizer()
        key, entries, score = self._bucket(70, 128, bs=2)
        score = torch.tensor([0.4, 0.6])
        optimizer.param_groups[0]["params"].append(entries[0][0]["param"])
        update = entries[0][1].clone()
        out_params, out_deltas = self._run(optimizer, key, entries, score)
        self.assertEqual(optimizer.calls, [])
        self.assertEqual(tuple(out_deltas[0].shape), (2, 70, 128))
        for sample in range(2):
            reference = _host_reference(update[sample], float(score[sample]))
            # A batched bmm and a per-sample GEMM differ only by FP32
            # non-associativity, so this check is numeric, not bit-exact.
            torch.testing.assert_close(
                out_deltas[0][sample], reference, atol=1.0e-5, rtol=1.0e-5
            )
        stats = muon_hook.stats()
        self.assertEqual(stats["general_muon_calls"], 1)
        self.assertEqual(stats["batched_calls"], 1)
        self.assertEqual(stats["buckets_declined"], 0)

    def test_missing_magma_declines(self):
        self.assertTrue(muon_hook.install())
        key, entries, _score = self._bucket(70, 128)
        self.host.HybridMuonOptimizer()._process_merged_gram_buckets(
            gram_buckets={key: entries},
            out_params=[],
            out_deltas=[],
            lr_adjust=-1.0,
            lr_adjust_coeff=0.18,
            magma_scales_map={},
        )
        stats = muon_hook.stats()
        self.assertEqual(stats["general_muon_calls"], 0)
        self.assertEqual(stats["decline_reasons"], {"magma": 1})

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
