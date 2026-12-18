# SPDX-License-Identifier: LGPL-3.0-or-later
"""CPU contract checks for the production DeePMD graph/loss adapter."""

import dataclasses
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from deepmd_musa_ext.nano.csr_core import CSRGraphUnsupported
from deepmd_musa_ext.nano.deepmd_csr_adapter import DPA4CTrainingAdapter
from deepmd_musa_ext.nano.frame_store import FrameStore, csr_from_rows


class FakeLoss:
    def __init__(self):
        self.calls = []

    def __call__(self, learning_rate, natoms, prediction, labels):
        self.calls.append(
            (learning_rate, natoms, float(labels["find_energy"]), float(labels["find_force"]))
        )
        energy_error = prediction["energy"].reshape(-1) - labels["energy"].reshape(-1)
        force_error = prediction["force"].reshape(-1) - labels["force"].reshape(-1)
        return energy_error.square().mean() / natoms + force_error.square().mean(), {}


class FakeAtomicModel:
    def __init__(self):
        self.topology_builds = 0

    def build_topologies(self, coord, n_node, box, *, atype, pair_excl):
        self.topology_builds += 1
        return {"n_node": n_node.clone(), "pair_excl": pair_excl}


class FakeAtomicModelWithoutTopologies:
    pair_excl = None


class FakeDPA4C(torch.nn.Module):
    def __init__(self, graph_api=True):
        super().__init__()
        self.T = torch.nn.Parameter(torch.ones((119, 8), dtype=torch.float64))
        self.other = torch.nn.ParameterList(
            [torch.nn.Parameter(torch.tensor(float(i + 1), dtype=torch.float64)) for i in range(16)]
        )
        self.atomic_model = FakeAtomicModel()
        self.graph_api = graph_api
        if not graph_api:
            self.forward_common_lower_graph = None
        self.last_graph = None

    def forward_ragged(self, *, coord, atype, n_node, box, fparam, aparam, spin, charge_spin):
        per_frame = []
        start = 0
        for count in n_node.tolist():
            per_frame.append(coord[start : start + count].sum() * self.other[0] + self.T[23, 0])
            start += count
        return {
            "energy": torch.stack(per_frame).reshape(-1, 1),
            "force": coord * self.other[1],
            "n_node": n_node,
        }

    def forward_common_lower_graph(self, atype, n_node, n_local, edge_index, edge_vec, edge_mask,
                                   destination_order=None, destination_row_ptr=None,
                                   source_order=None, source_row_ptr=None,
                                   destination_sorted=False, do_atomic_virial=False,
                                   fparam=None, aparam=None, charge_spin=None, spin=None,
                                   comm_dict=None, topologies=None):
        if not self.graph_api:
            raise AttributeError("graph API disabled")
        self.last_graph = {
            "atype": atype.detach().clone(),
            "n_node": n_node.detach().clone(),
            "n_local": n_local.detach().clone(),
            "edge_index": edge_index.detach().clone(),
            "edge_vec": edge_vec.detach().clone(),
            "edge_mask": edge_mask.detach().clone(),
            "destination_order": destination_order.detach().clone(),
            "destination_row_ptr": destination_row_ptr.detach().clone(),
            "source_order": source_order.detach().clone(),
            "source_row_ptr": source_row_ptr.detach().clone(),
            "destination_sorted": destination_sorted,
            "topologies": topologies,
        }
        energy = edge_vec.square().sum() * self.T[23, 0] + self.other[0]
        return {"energy": energy.reshape(1, 1), "force": edge_vec.sum().expand(atype.numel(), 3) * self.other[1]}

    def _translate_eager_call(self, result, atype, *, do_atomic_virial):
        return result


class FakeDPA4CFloat32(FakeDPA4C):
    def __init__(self, graph_api=True):
        super().__init__(graph_api=graph_api)
        self.T = torch.nn.Parameter(self.T.detach().float())
        self.other = torch.nn.ParameterList(
            [torch.nn.Parameter(value.detach().float()) for value in self.other]
        )


class FakeDPA4COldGraphAPI(FakeDPA4C):
    def forward_common_lower_graph(self, atype, n_node, n_local, edge_index, edge_vec,
                                   edge_mask, destination_order=None,
                                   destination_row_ptr=None, source_order=None,
                                   source_row_ptr=None, destination_sorted=False,
                                   do_atomic_virial=False, fparam=None, aparam=None,
                                   charge_spin=None, spin=None, comm_dict=None):
        return super().forward_common_lower_graph(
            atype, n_node, n_local, edge_index, edge_vec, edge_mask,
            destination_order, destination_row_ptr, source_order, source_row_ptr,
            destination_sorted, do_atomic_virial, fparam, aparam, charge_spin,
            spin, comm_dict, topologies=None,
        )


class FakeDPA4CLegacyEnergyOutput(FakeDPA4COldGraphAPI):
    def __init__(self):
        super().__init__()
        self._translate_eager_call = None

    def forward_common_lower_graph(self, atype, n_node, n_local, edge_index, edge_vec,
                                   edge_mask, destination_order=None,
                                   destination_row_ptr=None, source_order=None,
                                   source_row_ptr=None, destination_sorted=False,
                                   do_atomic_virial=False, fparam=None, aparam=None,
                                   charge_spin=None, spin=None, comm_dict=None):
        public = super().forward_common_lower_graph(
            atype, n_node, n_local, edge_index, edge_vec, edge_mask,
            destination_order, destination_row_ptr, source_order, source_row_ptr,
            destination_sorted, do_atomic_virial, fparam, aparam, charge_spin,
            spin, comm_dict,
        )
        atom_energy = public["energy"].expand(atype.numel(), 1)
        frame_energy = []
        start = 0
        for count in n_node.tolist():
            frame_energy.append(atom_energy[start : start + count].sum())
            start += count
        return {
            "energy": atom_energy,
            "energy_redu": torch.stack(frame_energy).reshape(-1, 1),
            "energy_derv_r": public["force"].reshape(-1, 1, 3),
            "energy_derv_c_redu": torch.zeros((len(n_node), 1, 9), dtype=atom_energy.dtype),
            "mask": torch.ones(atype.numel(), dtype=torch.int32),
        }


def make_batch(edge_bucket=None):
    fields = {
        "atype": np.zeros((2, 2), dtype=np.int32),
        "coord": np.asarray(
            [[[0.1, 0.0, 0.0], [9.9, 0.0, 0.0]], [[0.2, 0.0, 0.0], [9.8, 0.0, 0.0]]],
            dtype=np.float64,
        ),
        "cell": np.tile(np.eye(3, dtype=np.float64) * 10.0, (2, 1, 1)),
        "energy": np.zeros((2, 1), dtype=np.float64),
        "force": np.zeros((2, 2, 3), dtype=np.float64),
    }
    csr = csr_from_rows([[1], [0]], [[(-1, 0, 0)], [(1, 0, 0)]])
    return FrameStore(fields, [csr, csr]).assemble([0, 1], edge_bucket=edge_bucket)


class DPA4CAdapterTests(unittest.TestCase):
    def make_adapter(self, *, graph_api=True):
        loss = FakeLoss()
        adapter = DPA4CTrainingAdapter(
            FakeDPA4C(graph_api), loss, device="cpu", learning_rate=1e-3
        )
        return adapter, loss

    def test_official_checkpoint_model_default_prefix_is_normalized(self):
        state = {
            "_extra_state": {"model_params": "fixture"},
            "model.Default.weight": torch.tensor([1.0, 2.0]),
            "model.Default.bias": torch.tensor([3.0]),
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "pretrained-dev.pt"
            torch.save({"model": state}, path)
            loaded = DPA4CTrainingAdapter._load_checkpoint(path, device="cpu")
        self.assertEqual(set(loaded), {"weight", "bias"})
        self.assertTrue(torch.equal(loaded["weight"], state["model.Default.weight"]))
        self.assertTrue(torch.equal(loaded["bias"], state["model.Default.bias"]))

    def test_hybrid_muon_musa_fallback_uses_same_native_orthogonalizer(self):
        class Orthogonalizer:
            def _orthogonalize_impl(self, value):
                return value + 1

            def _compiled_call(self, value):
                return value + 100

        class Optimizer:
            def __init__(self):
                self.orthogonalizer = Orthogonalizer()

            def _get_gram_orthogonalizer(self):
                return self.orthogonalizer

        optimizer = Optimizer()
        native = optimizer.orthogonalizer._orthogonalize_impl
        self.assertEqual(
            DPA4CTrainingAdapter._use_eager_hybrid_muon_orthogonalizer(optimizer),
            "native_eager_gram_outside_compile",
        )
        installed = optimizer.orthogonalizer._compiled_call
        self.assertIs(installed.__self__, native.__self__)
        self.assertIs(installed.__func__, native.__func__)
        self.assertEqual(optimizer.orthogonalizer._compiled_call(2), 3)

    def test_radial_basis_direct_parameter_matches_view_values_and_gradients(self):
        class RadialBasis:
            def __init__(self, basis_type):
                self.adam_freqs = torch.nn.Parameter(
                    torch.tensor([[0.7, 1.3, 2.1]], dtype=torch.float64)
                )
                self.basis_type = basis_type
                self.pi_tensor = np.pi
                self.gaussian_coeff = -0.5
                self.apply_envelope = True

            def envelope(self, distance):
                return torch.exp(-distance.square() / 5.0)

        distance = torch.tensor([[0.0], [0.3], [1.4]], dtype=torch.float64)
        weight = torch.tensor([[1.0, -0.5, 0.3]], dtype=torch.float64)
        array_api = types.ModuleType("array_api_compat")
        array_api.array_namespace = lambda value: torch
        for basis_type in ("bessel", "gaussian"):
            direct = RadialBasis(basis_type)
            viewed = RadialBasis(basis_type)
            viewed.adam_freqs.data.copy_(direct.adam_freqs.data)
            with patch.dict("sys.modules", {"array_api_compat": array_api}):
                direct_result = DPA4CTrainingAdapter._radial_basis_direct_parameter_call(
                    direct, distance
                )
            freqs = viewed.adam_freqs[...]
            if basis_type == "bessel":
                x = distance * freqs
                z = x / viewed.pi_tensor
                pz = viewed.pi_tensor * z
                zero = z == 0.0
                safe_pz = torch.where(zero, torch.ones_like(pz), pz)
                sinc = torch.where(zero, torch.ones_like(pz), torch.sin(safe_pz) / safe_pz)
                viewed_result = freqs * sinc * viewed.envelope(distance)
            else:
                delta = distance - freqs
                viewed_result = torch.exp(delta.square() * viewed.gaussian_coeff) * viewed.envelope(distance)
            direct_grad = torch.autograd.grad(
                (direct_result * weight).sum(), direct.adam_freqs
            )[0]
            viewed_grad = torch.autograd.grad(
                (viewed_result * weight).sum(), viewed.adam_freqs
            )[0]
            torch.testing.assert_close(direct_result, viewed_result, rtol=0, atol=1e-14)
            torch.testing.assert_close(direct_grad, viewed_grad, rtol=0, atol=1e-14)

    def test_real_graph_contract_uses_neighbor_center_edges_and_edge_mask(self):
        adapter, _ = self.make_adapter()
        batch = make_batch(edge_bucket=1024)
        prediction = adapter.forward_csr_batch(batch)
        graph = adapter.model.last_graph
        self.assertEqual(graph["n_node"].tolist(), [2, 2])
        self.assertEqual(graph["n_local"].tolist(), [2, 2])
        self.assertEqual(graph["atype"].numel(), 4)
        self.assertEqual(graph["edge_index"].shape, (2, 1024))
        self.assertEqual(int(graph["edge_mask"].sum()), batch.edge_count)
        self.assertTrue(torch.all(graph["edge_vec"][~graph["edge_mask"]] == 0))
        self.assertEqual(graph["edge_index"][:, 0].tolist(), [1, 0])
        self.assertTrue(graph["destination_sorted"])
        self.assertTrue(torch.equal(graph["destination_order"], torch.arange(1024)))
        self.assertTrue(torch.equal(graph["destination_row_ptr"], torch.as_tensor(batch.row_ptr)))
        self.assertEqual(graph["source_order"][:4].tolist(), [1, 0, 3, 2])
        self.assertEqual(graph["source_row_ptr"].tolist(), [0, 1, 2, 3, 4])
        torch.testing.assert_close(graph["edge_vec"][0], torch.tensor([-0.2, 0.0, 0.0], dtype=torch.float64))
        self.assertEqual(tuple(prediction["n_node"].tolist()), (2, 2))
        self.assertEqual(adapter.parameter_map["T"].shape, (119, 8))
        self.assertEqual(len(adapter.parameter_map), 17)

    def test_fixed_frame_topology_is_reused_for_graph_replay(self):
        adapter, _ = self.make_adapter()
        batch = make_batch(edge_bucket=1024)
        adapter.forward_csr_batch(batch)
        adapter.forward_csr_batch(batch)
        self.assertEqual(adapter.model.atomic_model.topology_builds, 1)

    def test_native_energy_force_loss_keeps_per_frame_node_count(self):
        adapter, loss = self.make_adapter()
        batch = make_batch()
        prediction = adapter.forward_native_batch(batch.fields, n_node=batch.n_node)
        value = adapter.training_loss(prediction, batch)
        value.backward()
        self.assertTrue(torch.isfinite(value))
        self.assertEqual(loss.calls, [(1e-3, 2, 1.0, 1.0)])
        self.assertEqual(tuple(adapter.parameter_map["T"].grad.shape), (119, 8))

    def test_training_loss_can_isolate_energy_and_force_terms(self):
        adapter, loss = self.make_adapter()
        batch = make_batch()
        prediction = adapter.forward_native_batch(batch.fields, n_node=batch.n_node)
        adapter.training_loss(
            prediction, batch, find_energy=False, find_force=True
        )
        adapter.training_loss(
            prediction, batch, find_energy=True, find_force=False
        )
        self.assertEqual(loss.calls[-2:], [(1e-3, 2, 0.0, 1.0), (1e-3, 2, 1.0, 0.0)])

    def test_floating_inputs_and_labels_follow_model_parameter_dtype(self):
        loss = FakeLoss()
        adapter = DPA4CTrainingAdapter(
            FakeDPA4CFloat32(), loss, device="cpu", learning_rate=1e-3
        )
        batch = make_batch()
        inputs = adapter._flat_inputs(batch.fields, batch.n_node)
        self.assertEqual(inputs["coord"].dtype, torch.float32)
        self.assertEqual(inputs["box"].dtype, torch.float32)
        prediction = adapter.forward_native_batch(batch.fields, n_node=batch.n_node)
        objective = adapter.training_loss(prediction, batch)
        self.assertEqual(objective.dtype, torch.float32)
        self.assertEqual(loss.calls[-1][2:], (1.0, 1.0))

    def test_legacy_double_outputs_are_cast_before_model_precision_loss(self):
        adapter = DPA4CTrainingAdapter(
            FakeDPA4CFloat32(), FakeLoss(), device="cpu", learning_rate=1e-3
        )
        batch = make_batch()
        prediction = {
            "energy": torch.ones((2, 1), dtype=torch.float64, requires_grad=True),
            "force": torch.ones((4, 3), dtype=torch.float64, requires_grad=True),
        }
        objective = adapter.training_loss(prediction, batch)
        self.assertEqual(objective.dtype, torch.float32)
        objective.backward()
        self.assertIsNotNone(prediction["energy"].grad)
        self.assertIsNotNone(prediction["force"].grad)

    def test_missing_graph_api_fails_closed_without_native_fallback(self):
        adapter, _ = self.make_adapter(graph_api=False)
        with self.assertRaisesRegex(CSRGraphUnsupported, "no graph-lower API"):
            adapter.forward_csr_batch(make_batch())

    def test_malformed_edge_bucket_fails_before_model_execution(self):
        adapter, _ = self.make_adapter()
        batch = make_batch()
        malformed = dataclasses.replace(batch, shift=batch.shift[:-1])
        with self.assertRaisesRegex(ValueError, "edge bucket arrays"):
            adapter.forward_csr_batch(malformed)
        self.assertIsNone(adapter.model.last_graph)

    def test_malformed_reverse_csr_fails_closed_before_model_execution(self):
        adapter, _ = self.make_adapter()
        batch = make_batch(edge_bucket=1024)
        malformed_order = batch.source_order.copy()
        malformed_order[0], malformed_order[1] = malformed_order[1], malformed_order[0]
        malformed = dataclasses.replace(batch, source_order=malformed_order)
        with self.assertRaisesRegex(ValueError, "source CSR order"):
            adapter.forward_csr_batch(malformed)
        self.assertIsNone(adapter.model.last_graph)

    def test_compiled_graph_lower_is_lazy_cached_and_receives_prebuilt_csr(self):
        model = FakeDPA4C()
        model.atomic_model = FakeAtomicModelWithoutTopologies()
        calls = []

        def compiler(actual_model, fparam, aparam, charge_spin, spin, **kwargs):
            calls.append((actual_model, fparam, aparam, charge_spin, spin, kwargs))

            def lower(atype, n_node, n_local, edge_index, edge_vec, edge_mask,
                      destination_order, destination_row_ptr, source_order,
                      source_row_ptr, fparam, aparam, charge_spin, spin):
                return actual_model.forward_common_lower_graph(
                    atype, n_node, n_local, edge_index, edge_vec, edge_mask,
                    destination_order=destination_order,
                    destination_row_ptr=destination_row_ptr,
                    source_order=source_order,
                    source_row_ptr=source_row_ptr,
                    destination_sorted=True,
                )

            return lower, ()

        adapter = DPA4CTrainingAdapter(
            model,
            FakeLoss(),
            device="cpu",
            learning_rate=1e-3,
            compile_graph=True,
            graph_compiler=compiler,
        )
        batch = make_batch(edge_bucket=1024)
        first = adapter.forward_csr_batch(batch)
        second = adapter.forward_csr_batch(batch)
        self.assertEqual(len(calls), 1)
        self.assertIs(calls[0][0], model)
        self.assertEqual(tuple(first["n_node"].tolist()), (2, 2))
        self.assertEqual(tuple(second["energy"].shape), (1, 1))
        self.assertTrue(torch.equal(model.last_graph["destination_order"], torch.arange(1024)))

    def test_musa_donated_buffer_override_covers_lazy_compile_and_first_call(self):
        from torch._functorch import config as functorch_config

        adapter = DPA4CTrainingAdapter(
            FakeDPA4C(), FakeLoss(), device="cpu", learning_rate=1e-3
        )
        adapter.device = types.SimpleNamespace(type="musa")
        original_setting = functorch_config.donated_buffer
        observed = []

        class EdgeVector:
            def detach(self):
                return self

            def requires_grad_(self, value):
                return self

        def compile_lower(_inputs):
            observed.append(functorch_config.donated_buffer)

            def lower(*_args):
                observed.append(functorch_config.donated_buffer)
                return {"energy": object(), "force": object()}

            return lower

        adapter._compiled_lower = compile_lower
        adapter._compiled_task_buffers = lambda: ()
        result = adapter._forward_compiled_graph(
            {
                "spin": None, "fparam": None, "aparam": None,
                "charge_spin": None,
            },
            object(), object(), object(), EdgeVector(), object(),
            object(), object(), object(), object(), [],
        )
        self.assertEqual(observed, [False, False])
        self.assertIs(functorch_config.donated_buffer, original_setting)
        self.assertIn("n_node", result)

        class BackwardProbe:
            retain_graph = None

            def backward(self, *, retain_graph=False):
                observed.append(functorch_config.donated_buffer)
                self.retain_graph = retain_graph

        backward_probe = BackwardProbe()
        adapter.backward(backward_probe, retain_graph=True)
        self.assertEqual(observed, [False, False, False])
        self.assertTrue(backward_probe.retain_graph)
        self.assertIs(functorch_config.donated_buffer, original_setting)

    def test_compile_trace_uses_model_dtype_and_restores_deepmd_global(self):
        training = types.ModuleType("deepmd.pt_expt.train.training")
        training.GLOBAL_PT_FLOAT_PRECISION = torch.float64
        observed = []
        original_bmm = torch.bmm
        original_matmul = torch.matmul
        bmm_layouts = []
        matmul_layouts = []

        def recording_bmm(input, mat2, *, out=None):
            bmm_layouts.append((input.shape, input.stride(), mat2.shape, mat2.stride()))
            if out is None:
                return original_bmm(input, mat2)
            return original_bmm(input, mat2, out=out)

        def recording_matmul(input, other, *, out=None):
            if input.ndim >= 2 and other.ndim >= 2:
                matmul_layouts.append((input.shape, input.stride(), other.shape, other.stride()))
            if out is None:
                return original_matmul(input, other)
            return original_matmul(input, other, out=out)

        def compile_lower(model, fparam, aparam, charge_spin, spin, **kwargs):
            observed.append(training.GLOBAL_PT_FLOAT_PRECISION)
            singleton = torch.as_strided(
                torch.arange(4.0), (2, 1, 2), (2, 0, 1)
            )
            singleton_rhs = torch.ones((2, 2, 1))
            torch.bmm(singleton, singleton_rhs)
            torch.matmul(singleton, singleton_rhs)
            expanded = torch.ones((1, 2, 2)).expand(3, 2, 2)
            torch.bmm(expanded, torch.ones((3, 2, 1)))
            return lambda *args: {}, ()

        training._trace_and_compile_graph = compile_lower
        deepmd = types.ModuleType("deepmd")
        deepmd.__path__ = []
        pt_expt = types.ModuleType("deepmd.pt_expt")
        pt_expt.__path__ = []
        train = types.ModuleType("deepmd.pt_expt.train")
        train.__path__ = []
        modules = {
            "deepmd": deepmd,
            "deepmd.pt_expt": pt_expt,
            "deepmd.pt_expt.train": train,
            "deepmd.pt_expt.train.training": training,
        }
        adapter = DPA4CTrainingAdapter(
            FakeDPA4CFloat32(), FakeLoss(), device="cpu", learning_rate=1e-3
        )
        with patch.object(torch, "bmm", recording_bmm), patch.object(
            torch, "matmul", recording_matmul
        ):
            with patch.dict("sys.modules", modules):
                adapter._compiled_lower(
                    {"fparam": None, "aparam": None, "charge_spin": None, "spin": None}
                )
            self.assertIs(torch.bmm, recording_bmm)
            self.assertIs(torch.matmul, recording_matmul)
        self.assertEqual(observed, [torch.float32])
        self.assertIs(training.GLOBAL_PT_FLOAT_PRECISION, torch.float64)
        self.assertEqual(bmm_layouts[0][1], (2, 2, 1))
        self.assertEqual(bmm_layouts[0][3], (2, 1, 1))
        self.assertEqual(bmm_layouts[1][1], (4, 2, 1))
        self.assertIs(torch.bmm, original_bmm)
        self.assertEqual(matmul_layouts[0][1], (2, 2, 1))
        self.assertEqual(matmul_layouts[0][3], (2, 1, 1))
        self.assertEqual(
            [fix["mode"] for fix in adapter._bmm_stride_fixes],
            ["singleton-view", "singleton-view", "clone-expanded"],
        )
        self.assertIs(torch.matmul, original_matmul)

    def test_graph_lower_allows_models_without_topology_builder(self):
        adapter, _ = self.make_adapter()
        adapter.model.atomic_model = FakeAtomicModelWithoutTopologies()
        adapter.forward_csr_batch(make_batch())
        self.assertIsNone(adapter.model.last_graph["topologies"])

    def test_older_graph_lower_signature_omits_unavailable_optional_topologies(self):
        loss = FakeLoss()
        adapter = DPA4CTrainingAdapter(
            FakeDPA4COldGraphAPI(), loss, device="cpu", learning_rate=1e-3
        )
        adapter.model.atomic_model = FakeAtomicModelWithoutTopologies()
        adapter.forward_csr_batch(make_batch())
        self.assertIsNone(adapter.model.last_graph["topologies"])

    def test_legacy_graph_output_keys_map_to_native_energy_force_loss(self):
        adapter = DPA4CTrainingAdapter(
            FakeDPA4CLegacyEnergyOutput(), FakeLoss(), device="cpu", learning_rate=1e-3
        )
        adapter.model.atomic_model = FakeAtomicModelWithoutTopologies()
        batch = make_batch()
        prediction = adapter.forward_csr_batch(batch)
        self.assertEqual(tuple(prediction["energy"].shape), (2, 1))
        self.assertEqual(tuple(prediction["force"].shape), (4, 3))
        self.assertEqual(tuple(prediction["atom_energy"].shape), (4, 1))

    def test_absent_optimizer_is_reported_without_relabeling_parameters(self):
        adapter = DPA4CTrainingAdapter(
            FakeDPA4C(), FakeLoss(), device="cpu", learning_rate=1e-3
        )
        self.assertEqual(
            adapter.optimizer_receipt,
            {"name": None, "parameter_tensors": 0, "same_parameters": False},
        )

    def test_optimizer_must_own_all_native_parameters(self):
        model = FakeDPA4C()
        optimizer = torch.optim.SGD(list(model.parameters())[:-1], lr=1e-3)
        with self.assertRaisesRegex(ValueError, "exact 17 DeePMD model parameters"):
            DPA4CTrainingAdapter(
                model, FakeLoss(), device="cpu", learning_rate=1e-3, optimizer=optimizer
            )

    def test_hybrid_muon_without_adam_patterns_uses_native_name_routing(self):
        captured = {}

        class HybridMuonNoAdamPatterns:
            def __init__(
                self,
                params,
                lr,
                momentum,
                weight_decay,
                adam_betas,
                lr_adjust,
                lr_adjust_coeff,
                muon_mode,
                named_parameters=None,
            ):
                captured.update({
                    "lr": lr,
                    "momentum": momentum,
                    "weight_decay": weight_decay,
                    "adam_betas": adam_betas,
                    "lr_adjust": lr_adjust,
                    "lr_adjust_coeff": lr_adjust_coeff,
                    "muon_mode": muon_mode,
                    "named_parameters": tuple(named_parameters),
                })
                self.param_groups = [{"params": list(params)}]

        deepmd = types.ModuleType("deepmd")
        deepmd.__path__ = []
        pt = types.ModuleType("deepmd.pt")
        pt.__path__ = []
        optimizer_package = types.ModuleType("deepmd.pt.optimizer")
        optimizer_package.__path__ = []
        optimizer_module = types.ModuleType("deepmd.pt.optimizer.hybrid_muon")
        optimizer_module.HybridMuonOptimizer = HybridMuonNoAdamPatterns
        modules = {
            "deepmd": deepmd,
            "deepmd.pt": pt,
            "deepmd.pt.optimizer": optimizer_package,
            "deepmd.pt.optimizer.hybrid_muon": optimizer_module,
        }
        model = FakeDPA4C()
        with patch.dict("sys.modules", modules):
            optimizer = DPA4CTrainingAdapter._make_hybrid_muon(
                model, {"type": "HybridMuon"}, 1e-3
            )
        adapter = DPA4CTrainingAdapter(
            model, FakeLoss(), device="cpu", learning_rate=1e-3, optimizer=optimizer
        )
        self.assertEqual(len(optimizer.param_groups[0]["params"]), 17)
        self.assertEqual(adapter.optimizer_receipt["same_parameters"], True)
        self.assertNotIn("adam_patterns", captured)
        self.assertEqual(len(captured["named_parameters"]), 17)

    def test_extern_bmm_stride_adapter_stays_active_until_close(self):
        from torch._inductor.select_algorithm import extern_kernels

        adapter, _ = self.make_adapter()
        original = extern_kernels.bmm
        alias_original = getattr(extern_kernels, "bmm_with_supported_strides", None)
        singleton = torch.as_strided(torch.arange(4.0), (2, 1, 2), (2, 0, 1))
        rhs = torch.ones((2, 2, 1))
        out = torch.empty((2, 1, 1))
        try:
            adapter._install_extern_bmm_compat()
            wrapper = extern_kernels.bmm
            self.assertIsNot(wrapper, original)
            self.assertIs(extern_kernels.bmm_with_supported_strides, wrapper)
            result = extern_kernels.bmm(singleton, rhs, out=out)
            self.assertTrue(torch.equal(result, torch.tensor([[[1.0]], [[5.0]]])))
            self.assertEqual(adapter._bmm_stride_fixes[-1]["mode"], "singleton-view")
        finally:
            adapter.close()
        self.assertIs(extern_kernels.bmm, original)
        self.assertIs(
            getattr(extern_kernels, "bmm_with_supported_strides", None), alias_original
        )

if __name__ == "__main__":
    unittest.main()
