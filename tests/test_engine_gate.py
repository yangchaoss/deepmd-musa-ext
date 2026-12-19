# SPDX-License-Identifier: LGPL-3.0-or-later
"""CPU admission-gate checks for the ``fast_nano`` training-engine SPI.

``FastNanoEngine.supports`` validates one step request without launching any
MUSA kernel, so the accept path and every fail-closed refusal are exercised
here on CPU with real torch tensors. The parameters carry a stand-in device
tag because the MUSA device itself is absent; every other value is real.
"""

import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from deepmd_musa_ext.nano.spi_engine import (
    GROUP_BY_SUFFIX,
    T_SHAPE,
    T_SUFFIX,
    FastNanoEngine,
)

_FW3_SUFFIX = next(
    suffix
    for suffix, (short, _shape, _off, _size) in GROUP_BY_SUFFIX.items()
    if short == "fw3"
)


class _MusaDevice:
    type = "musa"


class _MusaTensor(torch.Tensor):
    """A real tensor whose device reports MUSA, standing in for the absent GPU."""

    @property
    def device(self):
        return _MusaDevice()


def _musa_parameter(shape):
    return _MusaTensor(torch.zeros(shape, dtype=torch.float32).requires_grad_(True))


def _cpu_parameter(shape):
    return torch.zeros(shape, dtype=torch.float32).requires_grad_(True)


def _nano_parameters():
    parameters = {f"model.{T_SUFFIX}": _musa_parameter(T_SHAPE)}
    for suffix, (_short, shape, _off, _size) in GROUP_BY_SUFFIX.items():
        parameters[f"model.{suffix}"] = _musa_parameter(shape)
    return parameters


def _fake_loss(**overrides):
    attributes = dict(
        has_e=True,
        has_f=True,
        use_huber=False,
        loss_func="mse",
        intensive_ener_virial=False,
        start_pref_e=0.02,
        limit_pref_e=2.0,
        start_pref_f=100.0,
        limit_pref_f=1.0,
        starter_learning_rate=1e-3,
    )
    attributes.update(overrides)
    return SimpleNamespace(**attributes)


def _fake_model():
    return SimpleNamespace(state_dict=lambda: {"fitting_net.out_bias": torch.zeros(119)})


def _valid_inputs(nframes=2, nat=2):
    return dict(
        coord=torch.arange(nframes * nat * 3, dtype=torch.float64).reshape(nframes, nat * 3),
        atype=torch.tensor([[0, 1]] * nframes, dtype=torch.int64),
        box=torch.tile(torch.eye(3, dtype=torch.float64).reshape(1, 9), (nframes, 1)) * 12.0,
    )


def _valid_labels(inputs):
    nframes, nat = inputs["atype"].shape
    return dict(
        energy=torch.zeros(nframes, dtype=torch.float64),
        force=torch.zeros(nframes, nat * 3, dtype=torch.float64),
        natoms=torch.full((nframes,), nat, dtype=torch.int64),
        find_energy=1.0,
        find_force=1.0,
    )


def _request(loss=None, parameters=None, inputs=None, labels=None):
    inputs = _valid_inputs() if inputs is None else inputs
    labels = _valid_labels(inputs) if labels is None else labels
    return SimpleNamespace(
        optimizer_name="HybridMuon",
        batch_size="auto:1024",
        task_key="task",
        parameters=_nano_parameters() if parameters is None else parameters,
        inputs=inputs,
        labels=labels,
        wrapper=SimpleNamespace(
            model={"task": _fake_model()},
            loss={"task": _fake_loss() if loss is None else loss},
        ),
    )


class EngineGateTests(unittest.TestCase):
    def setUp(self):
        # The native builds are absent on CPU; point both build env vars at a
        # temp tree so the engine object is real. supports() never loads them.
        self._temporary = tempfile.TemporaryDirectory()
        root = Path(self._temporary.name)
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
        self.addCleanup(self._temporary.cleanup)

    def test_nano_request_is_admitted_without_device_state(self):
        engine = FastNanoEngine()
        request = _request()
        self.assertTrue(engine.supports(request))
        self.assertEqual(engine.receipt["supports_checked"], 1)
        self.assertEqual(engine.receipt["supports_refused"], 0)
        self.assertEqual(engine.receipt["refusal_reasons"], {})
        self.assertEqual(engine._checked_request_id, id(request))
        # The admission gate never builds the fused core or opens a device.
        self.assertIsNone(engine._core)

    def test_repeated_nano_request_reuses_the_static_verdict(self):
        engine = FastNanoEngine()
        request = _request()
        self.assertTrue(engine.supports(request))
        self.assertTrue(engine.supports(request))
        self.assertEqual(engine.receipt["supports_checked"], 2)
        self.assertEqual(engine.receipt["supports_refused"], 0)

    def _refusals(self):
        base_inputs = _valid_inputs()
        base_labels = _valid_labels(base_inputs)

        adam = _request()
        adam.optimizer_name = "Adam"

        wrong_batch = _request()
        wrong_batch.batch_size = "auto:512"

        extra = _request()
        extra.parameters["model.mystery.weight"] = _musa_parameter((3, 3))

        wrong_shape = _request()
        wrong_shape.parameters[f"model.{_FW3_SUFFIX}"] = _musa_parameter((48, 48))

        cpu_parameters = {name: _cpu_parameter(tuple(value.shape)) for name, value in _nano_parameters().items()}
        cpu_device = _request(parameters=cpu_parameters)

        too_many = _request(inputs=_valid_inputs(nframes=65))

        energy_off = _request(labels=dict(base_labels, find_energy=0.0))
        force_off = _request(labels=dict(base_labels, find_force=0.0))

        return {
            "optimizer": adam,
            "batch_size": wrong_batch,
            "loss_function": _request(loss=_fake_loss(loss_func="mae")),
            "intensive": _request(loss=_fake_loss(intensive_ener_virial=True)),
            "huber": _request(loss=_fake_loss(use_huber=True)),
            "extra_parameter": extra,
            "wrong_shape": wrong_shape,
            "cpu_parameter": cpu_device,
            "too_many_frames": too_many,
            "energy_disabled": energy_off,
            "force_disabled": force_off,
        }

    def test_non_nano_requests_are_refused_without_raising(self):
        expected = {
            "optimizer": "is not HybridMuon",
            "batch_size": "is not auto:1024",
            "loss_function": "only the MSE loss is supported",
            "intensive": "intensive energy normalization is not supported",
            "huber": "Huber loss is not supported",
            "extra_parameter": "unexpected parameter",
            "wrong_shape": "expected (96, 1)",
            "cpu_parameter": "is not on MUSA",
            "too_many_frames": "frame count 65 is out of range",
            "energy_disabled": "energy term is disabled",
            "force_disabled": "force term is disabled",
        }
        cases = self._refusals()
        for label, request in cases.items():
            with self.subTest(label=label):
                engine = FastNanoEngine()
                self.assertFalse(engine.supports(request))
                self.assertEqual(engine.receipt["supports_checked"], 1)
                self.assertEqual(engine.receipt["supports_refused"], 1)
                reasons = engine.receipt["refusal_reasons"]
                self.assertEqual(len(reasons), 1)
                self.assertIn(expected[label], next(iter(reasons)))
                self.assertIsNone(engine._core)

    def test_missing_natoms_label_is_refused(self):
        engine = FastNanoEngine()
        inputs = _valid_inputs()
        labels = _valid_labels(inputs)
        del labels["natoms"]
        self.assertFalse(engine.supports(_request(inputs=inputs, labels=labels)))
        self.assertTrue(engine.receipt["refusal_reasons"])


if __name__ == "__main__":
    unittest.main()
