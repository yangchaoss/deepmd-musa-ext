# SPDX-License-Identifier: LGPL-3.0-or-later
"""Adapter from FrameStore CSR batches to DeePMD's native DPA4C graph/loss."""

from __future__ import annotations

import json
import inspect
import os
from pathlib import Path
from typing import Any, Mapping

from .csr_core import CSRGraphUnsupported


class DPA4CTrainingAdapter:
    """Run one DeePMD model through native-ragged and prebuilt-CSR paths.

    The adapter keeps the model and its original DeePMD energy/force loss.
    Native training uses ``forward_ragged``; the CSR path calls the graph-lower
    entry point with the same parameters and frame labels. It never steps an
    optimizer, so the original optimizer can consume the resulting
    ``param.grad`` tensors without a parameter remap.
    """

    def __init__(
        self,
        model: Any,
        loss: Any,
        *,
        device: Any,
        learning_rate: float,
        expected_parameter_count: int = 17,
        optimizer: Any = None,
        compile_graph: bool = False,
        graph_compiler: Any = None,
    ) -> None:
        import torch

        self.torch = torch
        self.device = torch.device(device)
        self.model = model.to(self.device)
        self.model.train()
        self.loss = loss
        self.learning_rate = float(learning_rate)
        if self.learning_rate <= 0:
            raise ValueError("learning_rate must be positive")
        params = [(name, value) for name, value in model.named_parameters() if value.requires_grad]
        if len(params) != expected_parameter_count:
            raise ValueError(
                f"expected {expected_parameter_count} trainable DPA4C parameters, got {len(params)}"
            )
        table_matches = [
            (name, value)
            for name, value in params
            if value.ndim == 2 and tuple(value.shape) == (119, 8)
        ]
        if len(table_matches) != 1:
            raise ValueError("the full 119x8 element table must be a unique trainable parameter")
        self.model_dtype = table_matches[0][1].dtype
        self.model.to(dtype=self.model_dtype)
        self._install_musa_mask_compat()
        self.parameter_map = {
            ("T" if tuple(value.shape) == (119, 8) else name): value
            for name, value in params
        }
        if len(self.parameter_map) != expected_parameter_count:
            raise ValueError("DPA4C parameter names collide after the T-table mapping")
        self._trainable = tuple(value for _, value in params)
        self.optimizer = optimizer
        self.optimizer_receipt = self._check_optimizer(optimizer)
        self.compile_graph = bool(compile_graph)
        self._graph_compiler = graph_compiler
        self._compiled_graph_lower = None
        self._compiled_task_buffer_order: tuple[str, ...] = ()
        self._validated_batches: dict[int, Any] = {}
        self._validated_flat_inputs: dict[int, tuple[Any, Any]] = {}

    def _install_musa_mask_compat(self) -> None:
        """Avoid MUSA ternary masking and data-dependent guards during graph trace.

        Stage 2 always presents the complete flat node axis and passes
        ``n_local == n_node``. Floating outputs use multiplication by the
        boolean row mask, which is traceable and supported by MUSA. Nonfinite
        values remain nonfinite under multiplication and therefore still fail
        the downstream loss instead of being hidden by masking.
        """
        if self.device.type != "musa":
            return
        atomic_model = getattr(self.model, "atomic_model", None)
        if atomic_model is None or not callable(
            getattr(atomic_model, "_finalize_atomic_ret", None)
        ):
            return

        import array_api_compat
        import math
        import types

        torch = self.torch

        def finalize(owner: Any, ret_dict: dict, atom_mask: Any, atype: Any) -> dict:
            xp = array_api_compat.array_namespace(atype)
            safe_atype = xp.where(
                owner.make_atom_mask(atype), atype, xp.zeros_like(atype)
            )
            ret_dict = owner.apply_out_stat(ret_dict, safe_atype)
            if owner.atom_excl is not None:
                atom_mask = xp.logical_and(
                    atom_mask, owner.atom_excl.build_type_exclude_mask(safe_atype)
                )
            lead = atom_mask.shape
            for key, output in ret_dict.items():
                trailing = math.prod(output.shape[len(lead) :])
                flat = xp.reshape(output, (*lead, trailing))
                if flat.is_floating_point():
                    flat = flat * atom_mask[..., None].to(dtype=flat.dtype)
                else:
                    flat = xp.where(atom_mask[..., None], flat, xp.zeros_like(flat))
                ret_dict[key] = xp.reshape(flat, output.shape)
            ret_dict["mask"] = xp.astype(atom_mask, xp.int32)
            return ret_dict

        atomic_model._finalize_atomic_ret = types.MethodType(finalize, atomic_model)

    def _check_optimizer(self, optimizer: Any) -> dict[str, Any]:
        if optimizer is None:
            return {"name": None, "parameter_tensors": 0, "same_parameters": False}
        params = [parameter for group in optimizer.param_groups for parameter in group["params"]]
        if len(params) != len(self._trainable) or {id(p) for p in params} != {
            id(p) for p in self._trainable
        }:
            raise ValueError("optimizer must own the exact 17 DeePMD model parameters")
        return {
            "name": type(optimizer).__name__,
            "parameter_tensors": len(params),
            "same_parameters": True,
        }

    @classmethod
    def from_trainer(cls, trainer: Any, *, task_key: str, device: Any) -> "DPA4CTrainingAdapter":
        """Bind the adapter to a live Trainer's model and original loss objects."""
        wrapper = trainer.wrapper
        if task_key not in wrapper.model or wrapper.loss is None or task_key not in wrapper.loss:
            raise ValueError(f"trainer does not expose model and loss for {task_key!r}")
        return cls(
            wrapper.model[task_key],
            wrapper.loss[task_key],
            device=device,
            learning_rate=trainer.scheduler.get_last_lr()[0],
            optimizer=trainer.optimizer,
            compile_graph=False,
        )

    @classmethod
    def from_config(cls, config_path: str | Path, *, device: Any) -> "DPA4CTrainingAdapter":
        """Build the real pt_expt DPA4C model and DeePMD EnergyLoss from JSON.

        The JSON contains ``model`` (a DeePMD model section), ``loss`` (the
        EnergyLoss constructor options), and optional ``learning_rate``. A
        checkpoint may be supplied as ``checkpoint`` with an explicit state
        dict path; no private path is embedded in the wheel.
        """
        from deepmd.pt_expt.loss.ener import EnergyLoss
        from deepmd.pt_expt.model.get_model import get_model

        config = json.loads(Path(config_path).read_text())
        model_config = config.get("model")
        if not isinstance(model_config, dict):
            raise ValueError("adapter config requires a model object")
        try:
            from deepmd.utils.model_preset import expand_model_preset
        except ModuleNotFoundError as exc:
            if exc.name != "deepmd.utils.model_preset":
                raise
            if "preset" in model_config:
                raise RuntimeError(
                    "this DeePMD host lacks model_preset; supply a fully expanded model config"
                ) from exc
            expanded_model = model_config
        else:
            expanded_model = expand_model_preset(model_config)
        model = get_model(expanded_model)
        checkpoint = config.get("checkpoint")
        if checkpoint is not None:
            state = cls._load_checkpoint(Path(checkpoint), device=device)
            missing, unexpected = model.load_state_dict(state, strict=True)
            if missing or unexpected:
                raise ValueError("strict model checkpoint load was incomplete")
        learning_rate = float(config.get("learning_rate", 1.0e-3))
        loss_options = dict(config.get("loss", {}))
        loss = EnergyLoss(starter_learning_rate=learning_rate, **loss_options)
        optimizer_options = config.get("optimizer", {})
        optimizer = (
            None
            if optimizer_options is None
            else cls._make_hybrid_muon(model, optimizer_options, learning_rate)
        )
        return cls(
            model,
            loss,
            device=device,
            learning_rate=learning_rate,
            optimizer=optimizer,
            compile_graph=bool(config.get("compile_graph", True)),
        )

    @staticmethod
    def _make_hybrid_muon(model: Any, options: Mapping[str, Any], learning_rate: float):
        optimizer_options = dict(options)
        if optimizer_options.get("type", "HybridMuon") != "HybridMuon":
            raise ValueError("Stage 2 feasibility requires the native HybridMuon optimizer")
        from deepmd.pt.optimizer.hybrid_muon import HybridMuonOptimizer

        import inspect

        if "adam_patterns" not in inspect.signature(HybridMuonOptimizer).parameters:
            raise RuntimeError(
                "installed HybridMuon lacks adam_patterns required by the native DPA4C route"
            )

        descriptor = model.atomic_model.descriptor
        route_patterns = getattr(descriptor, "adam_route_patterns", None)
        if callable(route_patterns):
            patterns = route_patterns()
        elif type(descriptor).__name__ == "DescrptDPA4C":
            # DeePMD 3.1 images predate the descriptor-owned route hook. Keep
            # the released R1-E DPA4C HybridMuon rule for the radial basis
            # reader so its sparse-gradient matrices stay on the AdamW path.
            patterns = ["radial_embedding.layers.0."]
        else:
            raise ValueError("DPA4C descriptor does not expose HybridMuon routing")
        return HybridMuonOptimizer(
            model.parameters(),
            lr=float(learning_rate),
            momentum=float(optimizer_options.get("momentum", 0.95)),
            weight_decay=float(optimizer_options.get("weight_decay", 0.001)),
            adam_betas=(
                float(optimizer_options.get("adam_beta1", 0.9)),
                float(optimizer_options.get("adam_beta2", 0.95)),
            ),
            lr_adjust=float(optimizer_options.get("lr_adjust", 0.0)),
            lr_adjust_coeff=float(optimizer_options.get("lr_adjust_coeff", 0.18)),
            muon_mode=str(optimizer_options.get("muon_mode", "slice")),
            named_parameters=model.named_parameters(),
            adam_patterns=patterns,
        )

    @staticmethod
    def _load_checkpoint(path: Path, *, device: Any) -> Mapping[str, Any]:
        import torch

        if not path.is_file():
            raise FileNotFoundError(path)
        raw = torch.load(path, map_location=device, weights_only=False)
        if isinstance(raw, dict) and "model" in raw and isinstance(raw["model"], dict):
            raw = raw["model"]
        if not isinstance(raw, dict):
            raise ValueError("checkpoint must contain a model state dict")
        return raw

    def parameters(self):
        return iter(self._trainable)

    def zero_grad(self, *, set_to_none: bool = True) -> None:
        for parameter in self._trainable:
            if set_to_none:
                parameter.grad = None
            elif parameter.grad is not None:
                parameter.grad.zero_()

    def _flat_inputs(self, fields: Mapping[str, Any], n_node: Any) -> dict[str, Any]:
        torch = self.torch
        atype = torch.as_tensor(fields["atype"], device=self.device, dtype=torch.long)
        coord = torch.as_tensor(
            fields["coord"], device=self.device, dtype=self.model_dtype
        )
        if not coord.is_floating_point():
            raise ValueError("coord must be floating point")
        counts = torch.as_tensor(n_node, device=self.device, dtype=torch.long).reshape(-1)
        atype = atype.reshape(-1)
        coord = coord.reshape(-1, 3)
        cached = self._validated_flat_inputs.get(id(fields))
        if cached is None or cached[0] is not fields or cached[1] is not n_node:
            if int(counts.sum().item()) != int(atype.numel()) or int(atype.numel()) != int(coord.shape[0]):
                raise ValueError("n_node, atype, and coord disagree on the concatenated node count")
            self._validated_flat_inputs[id(fields)] = (fields, n_node)
        box_value = fields.get("box", fields.get("cell"))
        box = None if box_value is None else torch.as_tensor(box_value, device=self.device, dtype=coord.dtype).reshape(-1, 3, 3)
        optional = {}
        for key in ("fparam", "aparam", "spin", "charge_spin"):
            value = fields.get(key)
            if value is None:
                optional[key] = None
                continue
            tensor = torch.as_tensor(value, device=self.device)
            if tensor.is_floating_point():
                tensor = tensor.to(dtype=coord.dtype)
            optional[key] = tensor.reshape(-1, 3) if key == "spin" else tensor
        if optional["aparam"] is not None:
            optional["aparam"] = optional["aparam"].reshape(coord.shape[0], -1)
        if optional["spin"] is not None and optional["spin"].shape != (coord.shape[0], 3):
            raise ValueError("spin must have shape (sum(n_node), 3)")
        return {"coord": coord, "atype": atype, "n_node": counts, "box": box, **optional}

    def forward_native_batch(self, fields: Mapping[str, Any], *, n_node: Any):
        inputs = self._flat_inputs(fields, n_node)
        forward = getattr(self.model, "forward_ragged", None)
        if not callable(forward):
            raise CSRGraphUnsupported("model has no native ragged forward for a multi-frame batch")
        return forward(**inputs)

    def _validate_csr_batch(
        self,
        batch: Any,
        atype: Any,
        edge_src: Any,
        col_idx: Any,
        mask: Any,
        row_ptr: Any,
        destination_order: Any,
        destination_row_ptr: Any,
        source_order: Any,
        source_row_ptr: Any,
        shift: Any,
        box: Any,
    ) -> None:
        torch = self.torch
        nodes = int(batch.atom_count)
        edges = int(batch.edge_count)
        capacity = int(batch.edge_bucket)
        if nodes != atype.numel() or edges < 0 or capacity < edges:
            raise ValueError("FrameStore node or edge counts are inconsistent")
        if (
            edge_src.numel() != capacity
            or col_idx.numel() != capacity
            or shift.shape != (capacity, 3)
            or mask.numel() != capacity
            or int(mask.sum().item()) != edges
            or row_ptr.shape != (nodes + 1,)
            or int(row_ptr[0].item()) != 0
            or int(row_ptr[-1].item()) != edges
            or bool(torch.any(row_ptr[1:] < row_ptr[:-1]))
        ):
            raise ValueError("edge bucket arrays disagree with the FrameStore receipt")
        expected_src = torch.repeat_interleave(
            torch.arange(nodes, device=self.device), row_ptr[1:] - row_ptr[:-1]
        )
        if expected_src.numel() != edges or not torch.equal(edge_src[:edges], expected_src):
            raise ValueError("FrameStore edge_src does not match the concatenated CSR")
        if edges and (
            bool(torch.any(col_idx[:edges] < 0))
            or bool(torch.any(col_idx[:edges] >= nodes))
        ):
            raise ValueError("FrameStore CSR neighbor is outside the concatenated node axis")
        if (
            destination_order.shape != (capacity,)
            or destination_row_ptr.shape != (nodes + 1,)
            or source_order.shape != (capacity,)
            or source_row_ptr.shape != (nodes + 1,)
            or not torch.equal(destination_row_ptr, row_ptr)
            or not torch.equal(
                destination_order,
                torch.arange(capacity, device=self.device, dtype=torch.long),
            )
        ):
            raise ValueError("FrameStore destination CSR ordering is invalid")
        source_key = torch.where(mask, col_idx, torch.full_like(col_idx, nodes))
        if capacity:
            if not torch.equal(
                torch.sort(source_order).values,
                torch.arange(capacity, device=self.device, dtype=torch.long),
            ):
                raise ValueError("FrameStore source order is not a permutation")
            ordered_source = source_key.index_select(0, source_order)
            if bool(torch.any(ordered_source[1:] < ordered_source[:-1])):
                raise ValueError("FrameStore source CSR order is not sorted")
        else:
            ordered_source = source_key
        expected_source_ptr = torch.searchsorted(
            ordered_source,
            torch.arange(nodes + 1, device=self.device, dtype=torch.long),
            right=False,
        )
        if not torch.equal(source_row_ptr, expected_source_ptr):
            raise ValueError("FrameStore source row pointers do not match its order")
        if box is None and edges and bool(torch.any(shift[:edges] != 0)):
            raise ValueError("periodic CSR shifts require a cell")
    def _compiled_lower(self, inputs: Mapping[str, Any]):
        if self._compiled_graph_lower is not None:
            return self._compiled_graph_lower
        compiler = self._graph_compiler
        precision_module = None
        previous_precision = None
        if compiler is None:
            try:
                import deepmd.pt_expt.train.training as training
            except (ImportError, AttributeError) as exc:
                raise CSRGraphUnsupported(
                    "installed DeePMD lacks the R1-E graph compile helper"
                ) from exc
            compiler = training._trace_and_compile_graph
            # R1-E traces with GLOBAL_PT_FLOAT_PRECISION. On the F image that
            # global defaults to FP64 while the loaded DPA4C table is FP32;
            # MUSA does not implement DOUBLE BMM. Match the synthetic trace to
            # the actual model dtype and restore the process setting afterwards.
            precision_module = training
            previous_precision = training.GLOBAL_PT_FLOAT_PRECISION
            training.GLOBAL_PT_FLOAT_PRECISION = self.model_dtype
        original_bmm = self.torch.bmm
        original_matmul = self.torch.matmul

        def bmm_with_supported_strides(input: Any, mat2: Any, *, out: Any = None):
            input = input.contiguous()
            mat2 = mat2.contiguous()
            if out is None:
                return original_bmm(input, mat2)
            return original_bmm(input, mat2, out=out)

        def matmul_with_supported_strides(input: Any, other: Any, *, out: Any = None):
            if getattr(input, "ndim", None) == 3 and getattr(other, "ndim", None) == 3:
                input = input.contiguous()
                other = other.contiguous()
            if out is None:
                return original_matmul(input, other)
            return original_matmul(input, other, out=out)

        # The MUSA backend can receive zero leading/inner strides from expanded
        # model tensors and rejects them as ldb=0. The traced graph records these
        # materializations for both torch.bmm and batched torch.matmul; restore
        # the process-global functions immediately afterwards.
        self.torch.bmm = bmm_with_supported_strides
        self.torch.matmul = matmul_with_supported_strides
        try:
            compiled, task_buffer_order = compiler(
                self.model,
                inputs["fparam"],
                inputs["aparam"],
                inputs["charge_spin"],
                inputs["spin"],
                compile_opts=None,
                task_buffers=None,
            )
        finally:
            self.torch.bmm = original_bmm
            self.torch.matmul = original_matmul
            if precision_module is not None:
                precision_module.GLOBAL_PT_FLOAT_PRECISION = previous_precision
        if not callable(compiled):
            raise CSRGraphUnsupported("graph compile helper returned a non-callable lower")
        self._compiled_task_buffer_order = tuple(task_buffer_order)
        self._compiled_graph_lower = compiled
        return compiled

    def _compiled_task_buffers(self) -> tuple[Any, ...]:
        atomic_model = getattr(self.model, "atomic_model", None)
        get_fitting = getattr(self.model, "get_fitting_net", None)
        values = []
        for name in self._compiled_task_buffer_order:
            if name.startswith("am/"):
                buffers = getattr(atomic_model, "_buffers", {})
                value = buffers.get(name[3:])
            else:
                if not callable(get_fitting):
                    raise CSRGraphUnsupported(
                        f"compiled graph requires unavailable fitting buffer {name!r}"
                    )
                value = getattr(get_fitting(), name, None)
            if not isinstance(value, self.torch.Tensor):
                raise CSRGraphUnsupported(
                    f"compiled graph task buffer {name!r} is unavailable"
                )
            values.append(value)
        return tuple(values)

    def _forward_compiled_graph(
        self,
        inputs: Mapping[str, Any],
        atype: Any,
        n_node: Any,
        edge_index: Any,
        edge_vec: Any,
        mask: Any,
        destination_order: Any,
        destination_row_ptr: Any,
        source_order: Any,
        source_row_ptr: Any,
        topologies: Any,
    ):
        torch = self.torch
        compiled = self._compiled_lower(inputs)
        if topologies:
            from deepmd.dpmodel.utils.neighbor_graph import flatten_topologies

            topology_values = flatten_topologies(topologies)
        else:
            topology_values = ()
        edge_leaf = edge_vec.detach().requires_grad_(True)
        spin = inputs["spin"]
        if spin is not None:
            spin = spin.detach().requires_grad_(True)
        prediction = compiled(
            atype,
            n_node,
            n_node,
            edge_index,
            edge_leaf,
            mask,
            destination_order,
            destination_row_ptr,
            source_order,
            source_row_ptr,
            inputs["fparam"],
            inputs["aparam"],
            inputs["charge_spin"],
            spin,
            *topology_values,
            *self._compiled_task_buffers(),
        )
        if not isinstance(prediction, Mapping) or not {"energy", "force"}.issubset(prediction):
            raise CSRGraphUnsupported("compiled graph lower did not return energy and force")
        prediction = dict(prediction)
        prediction["n_node"] = n_node
        return prediction

    def forward_csr_batch(self, batch: Any):
        torch = self.torch
        forward = getattr(self.model, "forward_common_lower_graph", None)
        if not callable(forward):
            raise CSRGraphUnsupported("installed DPA4C model has no graph-lower API")
        inputs = self._flat_inputs(batch.fields, batch.n_node)
        coord, atype, n_node, box = (inputs[k] for k in ("coord", "atype", "n_node", "box"))
        edge_src = torch.as_tensor(batch.edge_src, device=self.device, dtype=torch.long)
        col_idx = torch.as_tensor(batch.col_idx, device=self.device, dtype=torch.long)
        shift = torch.as_tensor(batch.shift, device=self.device, dtype=coord.dtype).reshape(-1, 3)
        mask = torch.as_tensor(batch.edge_mask, device=self.device, dtype=torch.bool).reshape(-1)
        row_ptr = torch.as_tensor(batch.row_ptr, device=self.device, dtype=torch.long)
        destination_order = torch.as_tensor(
            batch.destination_order, device=self.device, dtype=torch.long
        )
        destination_row_ptr = torch.as_tensor(
            batch.destination_row_ptr, device=self.device, dtype=torch.long
        )
        source_order = torch.as_tensor(
            batch.source_order, device=self.device, dtype=torch.long
        )
        source_row_ptr = torch.as_tensor(
            batch.source_row_ptr, device=self.device, dtype=torch.long
        )
        batch_key = id(batch)
        if self._validated_batches.get(batch_key) is not batch:
            self._validate_csr_batch(
                batch,
                atype,
                edge_src,
                col_idx,
                mask,
                row_ptr,
                destination_order,
                destination_row_ptr,
                source_order,
                source_row_ptr,
                shift,
                box,
            )
            self._validated_batches[batch_key] = batch
        if box is None:
            image = torch.zeros_like(shift)
        else:
            node_frame = torch.repeat_interleave(
                torch.arange(n_node.numel(), device=self.device), n_node
            )
            edge_frame = node_frame[edge_src.clamp(0, max(atype.numel() - 1, 0))]
            image = torch.bmm(
                shift.unsqueeze(1), box.index_select(0, edge_frame)
            ).squeeze(1)
        safe_center = edge_src.clamp(0, max(atype.numel() - 1, 0))
        safe_neighbor = col_idx.clamp(0, max(atype.numel() - 1, 0))
        edge_vec = coord.index_select(0, safe_neighbor) - coord.index_select(0, safe_center) + image
        edge_vec = edge_vec * mask[:, None].to(dtype=edge_vec.dtype)
        edge_index = torch.stack((safe_neighbor, safe_center), dim=0)
        atomic_model = self.model.atomic_model
        pair_excl = getattr(atomic_model, "pair_excl", None)
        topology_builder = getattr(atomic_model, "build_topologies", None)
        topologies = (
            topology_builder(coord.detach(), n_node, box, atype=atype, pair_excl=pair_excl)
            if callable(topology_builder)
            else None
        )
        optional = {
            "do_atomic_virial": False,
            "fparam": inputs["fparam"],
            "aparam": inputs["aparam"],
            "charge_spin": inputs["charge_spin"],
            "spin": inputs["spin"],
            "topologies": topologies,
            "destination_order": destination_order,
            "destination_row_ptr": destination_row_ptr,
            "source_order": source_order,
            "source_row_ptr": source_row_ptr,
            "destination_sorted": True,
        }
        try:
            signature = inspect.signature(forward)
        except (TypeError, ValueError) as exc:
            raise CSRGraphUnsupported(
                "cannot inspect graph-lower optional input contract"
            ) from exc
        accepts_kwargs = any(
            parameter.kind is inspect.Parameter.VAR_KEYWORD
            for parameter in signature.parameters.values()
        )
        forward_kwargs = {}
        for name, value in optional.items():
            if name in signature.parameters or accepts_kwargs:
                forward_kwargs[name] = value
            elif value is not None and not (name == "do_atomic_virial" and value is False):
                raise CSRGraphUnsupported(
                    f"graph-lower API cannot accept required input {name!r}"
                )
        if self.compile_graph:
            return self._forward_compiled_graph(
                inputs,
                atype,
                n_node,
                edge_index,
                edge_vec,
                mask,
                destination_order,
                destination_row_ptr,
                source_order,
                source_row_ptr,
                topologies,
            )
        raw = forward(
            atype, n_node, n_node, edge_index, edge_vec, mask, **forward_kwargs
        )
        translate = getattr(self.model, "_translate_eager_call", None)
        if callable(translate):
            prediction = translate(raw, atype, do_atomic_virial=False)
        elif {"energy", "force"}.issubset(raw):
            prediction = dict(raw)
        elif {"energy", "energy_redu", "energy_derv_r"}.issubset(raw):
            prediction = dict(raw)
            prediction["atom_energy"] = raw["energy"]
            prediction["energy"] = raw["energy_redu"]
            prediction["force"] = raw["energy_derv_r"].squeeze(-2)
            if "energy_derv_c_redu" in raw:
                prediction["virial"] = raw["energy_derv_c_redu"].squeeze(-2)
            if "energy_derv_c" in raw:
                prediction["atom_virial"] = raw["energy_derv_c"].squeeze(-2)
        else:
            raise CSRGraphUnsupported(
                "graph-lower outputs cannot be translated to native energy/force loss keys"
            )
        prediction["n_node"] = n_node
        return prediction

    def training_loss(self, prediction: Mapping[str, Any], batch: Any):
        fields = batch.fields
        loss_prediction = dict(prediction)
        for key in ("energy", "force"):
            value = loss_prediction.get(key)
            if value is not None and value.is_floating_point():
                loss_prediction[key] = value.to(dtype=self.model_dtype)
        labels = {
            key: self.torch.as_tensor(
                fields[key], device=self.device, dtype=self.model_dtype
            )
            for key in ("energy", "force")
        }
        for key in ("energy", "force"):
            labels[f"find_{key}"] = self.torch.ones(
                (), device=self.device, dtype=labels[key].dtype
            )
        natoms = int(fields["atype"].shape[-1])
        result = self.loss(self.learning_rate, natoms, loss_prediction, labels)
        loss = result[0] if isinstance(result, (tuple, list)) else result
        if not self.torch.is_tensor(loss) or loss.ndim != 0:
            raise TypeError("DeePMD EnergyLoss did not return a scalar tensor")
        return loss


def dpa4c_adapter_factory(*, device: Any, config_path: str | None = None):
    """Factory named by the standalone benchmark's ``--adapter`` option."""
    selected = config_path or os.environ.get("DEEPMD_CSR_ADAPTER_CONFIG")
    if selected is None:
        raise ValueError("supply --adapter-config or DEEPMD_CSR_ADAPTER_CONFIG")
    return DPA4CTrainingAdapter.from_config(selected, device=device)
