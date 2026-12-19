# SPDX-License-Identifier: LGPL-3.0-or-later
"""CPU contract checks for the folded R3-H HybridMuon step adapter.

The R3-H ``apply_step`` kernel and the hosting ``deepmd.pt.optimizer.hybrid_muon``
module are absent in a CPU test environment, so this module binds a small host
stub and CPU kernel doubles. Every other part is the wheel's real folding code
(``NativeHybridMuonNS5Orthogonalizer``): it must forward the exact Muon tensors,
momentum buffers and coefficients, reproduce an independently written eager
single-step result within 1e-5, and leave the untouched eager step in place
whenever the validated configuration does not match.
"""

import sys
import unittest
from types import SimpleNamespace

import torch

from deepmd_musa_ext.nano.native_hybridmuon_ns5 import NativeHybridMuonNS5Orthogonalizer

_NS_COEFFS = (3.4445, -4.7750, 2.0315)
_DOCUMENTED_LR_ADJUST_COEFF = 0.18
_TOLERANCE = 1e-5
_REAL_EMPTY = torch.empty


class _MusaDevice:
    type = "musa"


_MUSA_DEVICE = _MusaDevice()


class _MusaTensor(torch.Tensor):
    """A real CPU tensor whose device reports MUSA, standing in for the absent GPU."""

    @property
    def device(self):
        return _MUSA_DEVICE


def _newton_schulz5(matrix, steps=5):
    """Independent CPU Muon quintic Newton-Schulz orthogonalization."""
    a_coeff, b_coeff, c_coeff = _NS_COEFFS
    x = matrix / (matrix.pow(2).sum().sqrt() + 1e-7)
    for _ in range(steps):
        base = x @ x.transpose(-1, -2)
        poly = b_coeff * base + c_coeff * (base @ base)
        x = a_coeff * x + poly @ x
    return x


def _muon_step(param, grad, buffer, *, momentum, weight_decay, learning_rate, lr_adjust_coeff):
    """Independent CPU transcription of the folded Muon stage (no Magma damping)."""
    rows, cols = grad.shape
    buffer.mul_(momentum).add_(grad)
    update = grad + momentum * buffer
    orthogonal = _newton_schulz5(update) * (lr_adjust_coeff * max(rows, cols) ** 0.5)
    with torch.no_grad():
        param.mul_(1.0 - learning_rate * weight_decay).sub_(learning_rate * orthogonal)


class _FoldedMuonKernel:
    """CPU stand-in for the R3-H ``apply_step`` Muon launch."""

    def __init__(self, build_dir, *, compute=False):
        self.build_dir = build_dir
        self.compute = compute
        self.muon_calls = []
        self.adam_calls = []
        self.closed = False

    def apply_step(self, updates, parameters, **kwargs):
        self.muon_calls.append(
            {"updates": list(updates), "parameters": list(parameters), "kwargs": dict(kwargs)}
        )
        if not self.compute:
            return
        momentum = kwargs["momentum"]
        weight_decay = kwargs["weight_decay"]
        for update, parameter, buffer in zip(
            updates, parameters, kwargs["momentum_buffers"]
        ):
            live = buffer.clone()
            _muon_step(
                parameter,
                update.to(torch.float64),
                live,
                momentum=momentum,
                weight_decay=weight_decay,
                learning_rate=kwargs["learning_rate"],
                lr_adjust_coeff=kwargs["lr_adjust_coeff"],
            )
            buffer.copy_(live.to(buffer.dtype))

    def apply_adam(self, *args, **kwargs):
        self.adam_calls.append((args, kwargs))
        raise AssertionError("the folded numeric step routes no Adam entries")

    def close(self):
        self.closed = True


class _FoldedOrthogonalizerKernel:
    """CPU stand-in for the R3-H orthogonalizer launch used by the NS hook."""

    def __init__(self, build_dir):
        self.build_dir = build_dir
        self.muon_calls = []
        self.closed = False

    def apply_step(self, updates, parameters, *, learning_rate):
        assert learning_rate == 1.0
        for update, parameter in zip(updates, parameters):
            rows, cols = tuple(update.shape)
            parameter.copy_(
                _newton_schulz5(update) * (_DOCUMENTED_LR_ADJUST_COEFF * max(rows, cols) ** 0.5)
            )
        self.muon_calls.append(len(updates))

    def close(self):
        self.closed = True


def _host_stub():
    """Build the ``deepmd.pt.optimizer.hybrid_muon`` module the adapter imports."""
    module = SimpleNamespace()

    def _batched_newton_schulz_orth(updates):
        return _newton_schulz5(updates)

    class _GramNewtonSchulzOrthogonalizer:
        def _orthogonalize_impl(self, updates):
            return _newton_schulz5(updates)

    class HybridMuonOptimizer:
        def _step_impl(self, grad_map):
            # Eager reference: one explicit pass over the Muon route.
            for route in self._routing:
                group = self.param_groups[0]
                for entry in route["muon_params"]:
                    param = entry["param"]
                    grad = param.grad
                    if grad is None:
                        continue
                    state = self.state[param]
                    buffer = state.get("momentum_buffer")
                    if buffer is None:
                        buffer = torch.zeros_like(grad)
                        state["momentum_buffer"] = buffer
                    _muon_step(
                        param,
                        grad,
                        buffer,
                        momentum=group["momentum"],
                        weight_decay=group["weight_decay"],
                        learning_rate=group["lr"],
                        lr_adjust_coeff=group["lr_adjust_coeff"],
                    )

    module._batched_newton_schulz_orth = _batched_newton_schulz_orth
    module._GramNewtonSchulzOrthogonalizer = _GramNewtonSchulzOrthogonalizer
    module.HybridMuonOptimizer = HybridMuonOptimizer
    return module


class _FakeOptimizer:
    """Minimal shape of a DeePMD ``HybridMuonOptimizer`` for the folding contract."""

    def __init__(
        self,
        params,
        *,
        momentum=0.9,
        weight_decay=0.01,
        lr=1e-3,
        lr_adjust_coeff=_DOCUMENTED_LR_ADJUST_COEFF,
        magma_muon=False,
        per_parameter_adam_clock=False,
        lr_adjust=0.0,
        batch_size=1,
    ):
        self.state = {param: {} for param in params}
        self._routing = [
            {
                "muon_params": [
                    {
                        "param": param,
                        "rows": int(param.shape[0]),
                        "cols": int(param.shape[1]),
                        "batch_size": batch_size,
                    }
                    for param in params
                ],
                "adam_no_decay": [],
                "adam_decay": [],
            }
        ]
        self.param_groups = [
            {
                "params": list(params),
                "momentum": momentum,
                "weight_decay": weight_decay,
                "adam_betas": (0.9, 0.999),
                "lr_adjust": lr_adjust,
                "lr_adjust_coeff": lr_adjust_coeff,
                "magma_muon": magma_muon,
                "lr": lr,
                "lr_device": torch.tensor(lr),
                "beta1_pow_device": torch.tensor(1.0),
                "beta2_pow_device": torch.tensor(1.0),
                "enable_gram": True,
            }
        ]
        self._per_parameter_adam_clock = per_parameter_adam_clock


def _param_pair(shape, seed):
    """Deterministic parameter/gradient pair so independent runs start identical."""
    generator = torch.Generator().manual_seed(seed)
    param = torch.nn.Parameter(torch.randn(shape, generator=generator, dtype=torch.float32))
    param.grad = torch.randn(shape, generator=generator, dtype=torch.float32)
    return param


class FoldedHybridMuonTests(unittest.TestCase):
    def setUp(self):
        self._stub = _host_stub()
        self._added = ["deepmd", "deepmd.pt", "deepmd.pt.optimizer", "deepmd.pt.optimizer.hybrid_muon"]
        for name in self._added[:-1]:
            module = SimpleNamespace()
            module.__path__ = []
            sys.modules[name] = module
        stub = self._stub
        sys.modules["deepmd"] = sys.modules["deepmd"]
        sys.modules["deepmd.pt.optimizer.hybrid_muon"] = stub
        sys.modules["deepmd"].pt = sys.modules["deepmd.pt"]
        sys.modules["deepmd.pt"].optimizer = sys.modules["deepmd.pt.optimizer"]
        sys.modules["deepmd.pt.optimizer"].hybrid_muon = stub

    def tearDown(self):
        for name in self._added:
            sys.modules.pop(name, None)
        sys.modules.pop("deepmd_musa_ext.nano.native_hybridmuon_ns5", None)

    def make_adapter(self, kernel_factory=_FoldedMuonKernel):
        return NativeHybridMuonNS5Orthogonalizer("cpu-stub", native_cls=kernel_factory)

    def test_folded_step_matches_eager_and_cpu_reference(self):
        shapes = [(96, 96), (96, 1)]
        seeds = (5, 6)
        eager_impl = self._stub.HybridMuonOptimizer._step_impl
        adapter = self.make_adapter(lambda build_dir: _FoldedMuonKernel(build_dir, compute=True))
        adapter.install_folded_step()
        folded_impl = self._stub.HybridMuonOptimizer._step_impl
        try:
            runs = {}
            for label, impl in (("eager", eager_impl), ("folded", folded_impl)):
                optimizer = _FakeOptimizer(
                    [_param_pair(shape, seed) for shape, seed in zip(shapes, seeds)]
                )
                impl(optimizer, None)
                runs[label] = [param.detach().clone() for param in optimizer.param_groups[0]["params"]]

            reference = []
            for shape, seed in zip(shapes, seeds):
                param = _param_pair(shape, seed)
                _muon_step(
                    param,
                    param.grad.detach().clone(),
                    torch.zeros(shape),
                    momentum=0.9,
                    weight_decay=0.01,
                    learning_rate=1e-3,
                    lr_adjust_coeff=_DOCUMENTED_LR_ADJUST_COEFF,
                )
                reference.append(param.detach().clone())

            self.assertEqual(adapter.receipt["folded_steps"], 1)
            self.assertEqual(adapter.receipt["folded_fallbacks"], 0)
            for index, expected in enumerate(reference):
                folded = runs["folded"][index]
                eager = runs["eager"][index]
                floor = float(expected.abs().max())
                for label, actual in (("folded", folded), ("eager", eager)):
                    self.assertLess(float((actual - expected).abs().max()), _TOLERANCE)
                    self.assertLess(float((actual - expected).abs().max()) / floor, _TOLERANCE)
                self.assertLess(float((folded - eager).abs().max()), _TOLERANCE)
        finally:
            adapter.close()

    def test_folded_step_forwards_the_exact_muon_tensors_and_coefficients(self):
        param = _param_pair((96, 96), 11)
        optimizer = _FakeOptimizer(
            [param], momentum=0.87, weight_decay=0.02, lr=2e-3, magma_muon=True
        )
        adapter = self.make_adapter()
        adapter.install_folded_step()
        try:
            adapter._module.HybridMuonOptimizer._step_impl(optimizer, None)
            self.assertEqual(adapter.receipt["folded_steps"], 1)
            self.assertEqual(adapter.receipt["folded_fallbacks"], 0)
            kernel = adapter._native
            self.assertEqual(len(kernel.muon_calls), 1)
            call = kernel.muon_calls[0]
            self.assertEqual(len(call["updates"]), 1)
            self.assertIs(call["updates"][0], param.grad)
            self.assertIs(call["parameters"][0], param)
            self.assertIs(
                call["kwargs"]["momentum_buffers"][0],
                optimizer.state[param]["momentum_buffer"],
            )
            self.assertEqual(call["kwargs"]["momentum"], 0.87)
            self.assertEqual(call["kwargs"]["weight_decay"], 0.02)
            self.assertEqual(call["kwargs"]["learning_rate"], 2e-3)
            self.assertEqual(call["kwargs"]["lr_adjust_coeff"], _DOCUMENTED_LR_ADJUST_COEFF)
            score = call["kwargs"]["magma_scores"][0]
            self.assertIs(score, optimizer.state[param]["magma_score"])
            self.assertEqual(float(score), 0.5)
        finally:
            adapter.close()

    def test_out_of_range_configuration_falls_back_to_the_eager_step(self):
        cases = {
            "adam_clock": (dict(per_parameter_adam_clock=True), (96, 96)),
            "lr_adjust": (dict(lr_adjust=0.5), (96, 96)),
            "oversized_matrix": ({}, (128, 128)),
            "batched_matrix": (dict(batch_size=4), (96, 96)),
        }
        for label, (options, shape) in cases.items():
            with self.subTest(label=label):
                adapter = self.make_adapter()
                adapter.install_folded_step()
                try:
                    param = _param_pair(shape, 3)
                    optimizer = _FakeOptimizer([param], **options)
                    before = param.detach().clone()
                    adapter._module.HybridMuonOptimizer._step_impl(optimizer, None)
                    self.assertEqual(adapter.receipt["folded_steps"], 0)
                    self.assertEqual(adapter.receipt["folded_fallbacks"], 1)
                    self.assertEqual(adapter._native.muon_calls, [])
                    self.assertFalse(torch.equal(param.detach(), before))
                    self.assertFalse(
                        torch.equal(optimizer.state[param]["momentum_buffer"], torch.zeros(shape))
                    )
                finally:
                    adapter.close()

    def test_grad_map_request_falls_back_to_the_eager_step(self):
        adapter = self.make_adapter()
        adapter.install_folded_step()
        try:
            param = _param_pair((96, 96), 7)
            optimizer = _FakeOptimizer([param])
            adapter._module.HybridMuonOptimizer._step_impl(optimizer, {})
            self.assertEqual(adapter.receipt["folded_steps"], 0)
            self.assertEqual(adapter.receipt["folded_fallbacks"], 1)
            self.assertEqual(adapter._native.muon_calls, [])
        finally:
            adapter.close()

    def test_install_is_idempotent_and_close_restores_the_host(self):
        original_step = self._stub.HybridMuonOptimizer._step_impl
        original_square = self._stub._batched_newton_schulz_orth
        adapter = self.make_adapter()
        adapter.install_folded_step()
        installed = self._stub.HybridMuonOptimizer._step_impl
        adapter.install_folded_step()
        self.assertIs(self._stub.HybridMuonOptimizer._step_impl, installed)
        adapter.close()
        self.assertIs(self._stub.HybridMuonOptimizer._step_impl, original_step)
        self.assertIs(self._stub._batched_newton_schulz_orth, original_square)
        self.assertTrue(adapter._native.closed)

    def test_square_hook_matches_the_cpu_reference_and_reuses_storage(self):
        updates = _MusaTensor(torch.randn(3, 96, 96, dtype=torch.float32))
        # The kernel orthogonalizes each matrix independently, like the adapter.
        reference = torch.stack(
            [-_newton_schulz5(matrix.detach().clone()) for matrix in updates]
        )
        adapter = self.make_adapter(_FoldedOrthogonalizerKernel)
        try:
            with _stubbed_empty():
                output = adapter._orthogonalize_square(updates)
            self.assertLess(float((output - reference).abs().max()), _TOLERANCE)
            self.assertEqual(adapter.receipt["cxx_square_calls"], 1)
            self.assertEqual(adapter.receipt["cxx_matrices"], 3)
            self.assertEqual(adapter._native.muon_calls, [3])
            self.assertEqual(len(adapter._buffers), 1)
            with _stubbed_empty():
                again = adapter._orthogonalize_square(updates)
            self.assertLess(float((again - reference).abs().max()), _TOLERANCE)
            self.assertEqual(len(adapter._buffers), 1)
        finally:
            adapter.close()

    def test_orthogonalizer_shape_gate_falls_back_before_device_checks(self):
        adapter = self.make_adapter()
        recorded = []

        def eager(updates):
            recorded.append(tuple(updates.shape))
            return updates * 2.0

        adapter.bind_native_fallback(eager)
        try:
            oversized = torch.randn(128, 128)
            result = adapter(oversized)
            self.assertTrue(torch.equal(result, oversized * 2.0))
            self.assertEqual(adapter.receipt["native_fallback_shapes"], [(128, 128)])
            self.assertEqual(adapter.receipt["cxx_matrices"], 0)
        finally:
            adapter.close()

        adapter = self.make_adapter()
        try:
            with self.assertRaises(ValueError):
                adapter(torch.randn(128, 128))
            self.assertEqual(adapter.receipt["cxx_gram_calls"], 1)
        finally:
            adapter.close()


class _stubbed_empty:
    """Make ``torch.empty`` ignore the stand-in device tag during the NS hook test."""

    def __enter__(self):
        torch.empty = lambda size, *, dtype=None, device=None, **rest: _REAL_EMPTY(size, dtype=dtype)
        return self

    def __exit__(self, *exc):
        torch.empty = _REAL_EMPTY
        return False


if __name__ == "__main__":
    unittest.main()
