# SPDX-License-Identifier: LGPL-3.0-or-later
"""Adapter from FrameStore CSR batches to DeePMD's native DPA4C graph/loss."""

from __future__ import annotations

import json
import inspect
import importlib
import os
from contextlib import nullcontext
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
        csr_force_reducer: Any = None,
        csr_force_probe_only: bool = False,
        hybridmuon_orthogonalizer: Any = None,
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
        self._hybridmuon_orthogonalizer = hybridmuon_orthogonalizer
        if optimizer is not None and self.device.type == "musa":
            self.optimizer_receipt["step_orthogonalizer"] = (
                self._use_eager_hybrid_muon_orthogonalizer(
                    optimizer, hybridmuon_orthogonalizer
                )
            )
        self.compile_graph = bool(compile_graph)
        self._graph_compiler = graph_compiler
        self._compiled_graph_lower = None
        self._compiled_task_buffer_order: tuple[str, ...] = ()
        self._bmm_stride_fixes: list[dict[str, Any]] = []
        self._extern_bmm_namespace = None
        self._extern_bmm_original = None
        self._extern_bmm_wrapper = None
        self._extern_bmm_had_original = False
        self._extern_bmm_alias_original = None
        self._extern_bmm_alias_had_original = False
        self._validated_batches: dict[int, Any] = {}
        self._validated_flat_inputs: dict[int, tuple[Any, Any]] = {}
        self._topology_cache: dict[int, tuple[Any, Any]] = {}
        self._radial_basis_module = None
        self._radial_basis_original_call = None
        self._radial_basis_call_wrapper = None
        self._csr_force_reducer = csr_force_reducer
        self._csr_force_probe_only = bool(csr_force_probe_only)
        self._csr_force_contracts: list[dict[str, Any]] = []
        self._csr_force_wrapper = None
        self._csr_force_original_refs: list[tuple[dict[str, Any], str, Any]] = []
        if csr_force_reducer is not None:
            self._install_csr_force_reducer(csr_force_reducer)
            self.optimizer_receipt["csr_force_contracts"] = self._csr_force_contracts
            self.optimizer_receipt["csr_force_reducer_status"] = (
                "probe-only" if self._csr_force_probe_only else "enabled-with-row-capacity-fallback"
            )
        if self.device.type == "musa":
            self._install_musa_adam_freqs_compat()

    def _install_csr_force_reducer(self, reducer: Any) -> None:
        """Patch loaded DeePMD call sites only when Stage 2 CSR is active."""
        if not callable(reducer):
            raise TypeError("csr_force_reducer must be callable")
        import importlib
        import sys

        from .csr_force import make_csr_edge_energy_deriv

        try:
            edge_module = importlib.import_module(
                "deepmd.pt_expt.model.edge_transform_output"
            )
            original = edge_module.edge_energy_deriv
        except (ImportError, AttributeError) as exc:
            raise CSRGraphUnsupported(
                "installed DeePMD lacks the verified edge_energy_deriv hook"
            ) from exc
        if getattr(original, "__deepmd_musa_csr_force__", False):
            raise CSRGraphUnsupported(
                "a CSR force reducer is already installed in this process"
            )
        wrapper = make_csr_edge_energy_deriv(
            original,
            reducer,
            probe_only=self._csr_force_probe_only,
            contract_receipt=self._csr_force_contracts,
        )
        references = []
        for module in tuple(sys.modules.values()):
            namespace = getattr(module, "__dict__", None)
            if not isinstance(namespace, dict):
                continue
            for name, value in tuple(namespace.items()):
                if value is original:
                    namespace[name] = wrapper
                    references.append((namespace, name, original))
        if not references:
            raise CSRGraphUnsupported(
                "no loaded DeePMD edge_energy_deriv reference was available to patch"
            )
        self._csr_force_wrapper = wrapper
        self._csr_force_original_refs = references
        self.optimizer_receipt["csr_force_reducer"] = getattr(
            reducer, "__module__", "external"
        ) + "." + getattr(reducer, "__name__", type(reducer).__name__)

    def _csr_force_context(self):
        if self._csr_force_wrapper is None:
            return nullcontext()
        from .csr_force import csr_force_graph_scope

        return csr_force_graph_scope()

    @staticmethod
    def _radial_basis_direct_parameter_call(owner: Any, distance: Any) -> Any:
        """Evaluate the native radial formula from the Parameter without a view."""
        import array_api_compat

        xp = array_api_compat.array_namespace(distance)
        freqs = owner.adam_freqs
        if owner.basis_type == "bessel":
            x = distance * freqs
            z = x / owner.pi_tensor
            pz = owner.pi_tensor * z
            zero = z == 0.0
            safe_pz = xp.where(zero, xp.ones_like(pz), pz)
            sinc = xp.where(zero, xp.ones_like(pz), xp.sin(safe_pz) / safe_pz)
            raw = freqs * sinc
        elif owner.basis_type == "gaussian":
            delta = distance - freqs
            raw = xp.exp(delta * delta * owner.gaussian_coeff)
        else:
            raise CSRGraphUnsupported(
                f"unsupported radial basis type {owner.basis_type!r}"
            )
        if owner.apply_envelope:
            return raw * owner.envelope(distance)
        return raw

    def _install_musa_adam_freqs_compat(self) -> None:
        """Avoid tracing the trainable radial-frequency slice as a closed view."""
        atomic_model = getattr(self.model, "atomic_model", None)
        descriptor = getattr(atomic_model, "descriptor", None)
        radial = getattr(descriptor, "radial_basis", None)
        if radial is None:
            return
        radial_class = type(radial)
        if not any(
            cls.__name__ == "RadialBasis"
            and cls.__module__ == "deepmd.dpmodel.descriptor.dpa4_nn.radial"
            for cls in radial_class.__mro__
        ):
            raise CSRGraphUnsupported(
                "MUSA DPA4C radial basis does not expose the verified RadialBasis contract"
            )
        parameter = getattr(radial, "adam_freqs", None)
        if (
            not isinstance(parameter, self.torch.Tensor)
            or not parameter.requires_grad
            or parameter.ndim != 2
            or parameter.shape[0] != 1
        ):
            raise CSRGraphUnsupported(
                "MUSA DPA4C adam_freqs is not a trainable single-row tensor"
            )
        original = getattr(radial, "call", None)
        if not callable(original):
            raise CSRGraphUnsupported("MUSA DPA4C radial basis has no native call method")
        import types

        wrapper = types.MethodType(self._radial_basis_direct_parameter_call, radial)
        radial.call = wrapper
        self._radial_basis_module = radial
        self._radial_basis_original_call = original
        self._radial_basis_call_wrapper = wrapper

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

    @staticmethod
    def _use_eager_hybrid_muon_orthogonalizer(
        optimizer: Any, external_orthogonalizer: Any = None
    ) -> str:
        """Keep the native Muon update outside the MUSA Dynamo graph.

        The installed HybridMuon implementation compiles its Gram
        Newton-Schulz helper internally. On MUSA, Dynamo cannot lower its
        ``torch.bmm`` path. Replacing only that call target with the same
        native implementation leaves the optimizer algorithm and state
        transitions intact while allowing the compiled model backward to feed
        the original optimizer step.
        """
        getter = getattr(optimizer, "_get_gram_orthogonalizer", None)
        if not callable(getter):
            raise CSRGraphUnsupported(
                "MUSA HybridMuon lacks the Gram orthogonalizer execution hook"
            )
        orthogonalizer = getter()
        eager = getattr(orthogonalizer, "_orthogonalize_impl", None)
        compiled = getattr(orthogonalizer, "_compiled_call", None)
        if not callable(eager) or not callable(compiled):
            raise CSRGraphUnsupported(
                "MUSA HybridMuon Gram orthogonalizer has no verified eager/compiled pair"
            )
        if external_orthogonalizer is not None:
            if not callable(external_orthogonalizer):
                raise CSRGraphUnsupported("external HybridMuon orthogonalizer is not callable")
            bind_fallback = getattr(external_orthogonalizer, "bind_native_fallback", None)
            if callable(bind_fallback):
                bind_fallback(eager)
            orthogonalizer._compiled_call = external_orthogonalizer
            return (
                "external:" + getattr(external_orthogonalizer, "__module__", "plugin")
                + "." + getattr(external_orthogonalizer, "__name__", type(external_orthogonalizer).__name__)
            )
        orthogonalizer._compiled_call = eager
        return "native_eager_gram_outside_compile"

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
        reducer_spec = config.get("csr_force_reducer")
        reducer = None
        if reducer_spec is not None:
            from .csr_force import import_reducer

            if not isinstance(reducer_spec, str):
                raise ValueError("csr_force_reducer must be an importable.module:function string")
            reducer = import_reducer(reducer_spec)
        force_probe_only = bool(config.get("csr_force_probe_only", False))
        orthogonalizer_spec = config.get("hybridmuon_orthogonalizer")
        external_orthogonalizer = None
        if orthogonalizer_spec is not None:
            if not isinstance(orthogonalizer_spec, str):
                raise ValueError(
                    "hybridmuon_orthogonalizer must be an importable.module:factory string"
                )
            module_name, separator, attribute = orthogonalizer_spec.partition(":")
            if not separator or not module_name or not attribute:
                raise ValueError(
                    "hybridmuon_orthogonalizer must use importable.module:factory syntax"
                )
            factory = getattr(importlib.import_module(module_name), attribute)
            if not callable(factory):
                raise TypeError("hybridmuon_orthogonalizer factory is not callable")
            external_orthogonalizer = factory(
                build_dir=config.get("hybridmuon_build_dir")
            )
        return cls(
            model,
            loss,
            device=device,
            learning_rate=learning_rate,
            optimizer=optimizer,
            compile_graph=bool(config.get("compile_graph", True)),
            csr_force_reducer=reducer,
            csr_force_probe_only=force_probe_only,
            hybridmuon_orthogonalizer=external_orthogonalizer,
        )

    @staticmethod
    def _make_hybrid_muon(model: Any, options: Mapping[str, Any], learning_rate: float):
        optimizer_options = dict(options)
        if optimizer_options.get("type", "HybridMuon") != "HybridMuon":
            raise ValueError("Stage 2 feasibility requires the native HybridMuon optimizer")
        from deepmd.pt.optimizer.hybrid_muon import HybridMuonOptimizer

        import inspect

        init_parameters = inspect.signature(HybridMuonOptimizer).parameters
        kwargs = dict(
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
        )
        # Some DeePMD releases route `adam_` parameters by name and do not
        # accept adam_patterns. Use the descriptor hook only when the installed
        # constructor actually exposes that option.
        if "adam_patterns" in init_parameters:
            descriptor = model.atomic_model.descriptor
            route_patterns = getattr(descriptor, "adam_route_patterns", None)
            if callable(route_patterns):
                kwargs["adam_patterns"] = route_patterns()
            elif type(descriptor).__name__ == "DescrptDPA4C":
                kwargs["adam_patterns"] = ["radial_embedding.layers.0."]
            else:
                raise ValueError("DPA4C descriptor does not expose HybridMuon routing")
        return HybridMuonOptimizer(model.parameters(), **kwargs)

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
        state = dict(raw)
        state.pop("_extra_state", None)
        prefix = "model.Default."
        model_keys = tuple(state)
        if model_keys and all(name.startswith(prefix) for name in model_keys):
            state = {name[len(prefix) :]: value for name, value in state.items()}
        return state

    def _normalize_bmm_operand(self, value: Any) -> Any:
        """Normalize zero strides that MUSA's BMM lowering cannot consume."""
        try:
            sizes = tuple(value.shape)
            strides = tuple(value.stride())
        except (AttributeError, RuntimeError, TypeError):
            return value
        zero_strides = [index for index, stride in enumerate(strides) if stride == 0]
        if not zero_strides:
            return value
        expanded = [index for index in zero_strides if sizes[index] != 1]
        if expanded:
            if len(self._bmm_stride_fixes) < 128:
                self._bmm_stride_fixes.append(
                    {"shape": tuple(map(str, sizes)), "stride": strides, "mode": "clone-expanded"}
                )
            return value.clone(memory_format=self.torch.contiguous_format)

        # Match PR-2.1's no-copy compatibility view. Singleton axes have no
        # address effect, but MUSA BMM reads their leading stride as ldb;
        # `.contiguous()` leaves these zero strides untouched.
        canonical = list(strides)
        wanted = 1
        for index in range(len(sizes) - 1, -1, -1):
            if sizes[index] == 1 and canonical[index] == 0:
                canonical[index] = wanted
            wanted *= max(1, sizes[index])
        if len(self._bmm_stride_fixes) < 128:
            self._bmm_stride_fixes.append(
                {"shape": tuple(map(str, sizes)), "stride": strides, "mode": "singleton-view"}
            )
        return self.torch.as_strided(
            value,
            size=sizes,
            stride=tuple(canonical),
            storage_offset=value.storage_offset(),
        )

    def _install_extern_bmm_compat(self) -> None:
        """Keep BMM layout fixes active through compiled forward and backward."""
        if self._extern_bmm_wrapper is not None:
            return
        try:
            from torch._inductor.select_algorithm import extern_kernels
        except ImportError as exc:
            raise CSRGraphUnsupported("Inductor extern-kernel namespace is unavailable") from exc
        try:
            original = getattr(extern_kernels, "bmm")
            had_original = True
        except AttributeError:
            original = None
            had_original = False
        try:
            alias_original = getattr(extern_kernels, "bmm_with_supported_strides")
            alias_had_original = True
        except AttributeError:
            alias_original = None
            alias_had_original = False
        bmm_impl = original if callable(original) else self.torch.bmm

        def compatible_extern_bmm(input: Any, mat2: Any, *, out: Any = None):
            input = self._normalize_bmm_operand(input)
            mat2 = self._normalize_bmm_operand(mat2)
            if out is None:
                return bmm_impl(input, mat2)
            return bmm_impl(input, mat2, out=out)

        try:
            extern_kernels.bmm = compatible_extern_bmm
            extern_kernels.bmm_with_supported_strides = compatible_extern_bmm
        except (AttributeError, TypeError) as exc:
            if had_original:
                extern_kernels.bmm = original
            else:
                try:
                    delattr(extern_kernels, "bmm")
                except AttributeError:
                    pass
            raise CSRGraphUnsupported("cannot install MUSA Inductor BMM stride adapter") from exc
        self._extern_bmm_namespace = extern_kernels
        self._extern_bmm_original = original
        self._extern_bmm_wrapper = compatible_extern_bmm
        self._extern_bmm_had_original = had_original
        self._extern_bmm_alias_original = alias_original
        self._extern_bmm_alias_had_original = alias_had_original

    def close(self) -> None:
        """Restore process-global Inductor hooks after the adapter's last backward."""
        for namespace, name, original in reversed(self._csr_force_original_refs):
            if namespace.get(name) is self._csr_force_wrapper:
                namespace[name] = original
        self._csr_force_original_refs.clear()
        self._csr_force_wrapper = None
        self._csr_force_reducer = None
        external_orthogonalizer = self._hybridmuon_orthogonalizer
        close_external = getattr(external_orthogonalizer, "close", None)
        if callable(close_external):
            close_external()
        self._hybridmuon_orthogonalizer = None
        radial = self._radial_basis_module
        wrapper = self._radial_basis_call_wrapper
        if radial is not None and wrapper is not None:
            if getattr(radial, "call", None) is wrapper:
                radial.call = self._radial_basis_original_call
            self._radial_basis_module = None
            self._radial_basis_original_call = None
            self._radial_basis_call_wrapper = None
        self._topology_cache.clear()
        namespace = self._extern_bmm_namespace
        wrapper = self._extern_bmm_wrapper
        if namespace is not None and wrapper is not None:
            try:
                if getattr(namespace, "bmm", None) is wrapper:
                    if self._extern_bmm_had_original:
                        namespace.bmm = self._extern_bmm_original
                    else:
                        delattr(namespace, "bmm")
                if getattr(namespace, "bmm_with_supported_strides", None) is wrapper:
                    if self._extern_bmm_alias_had_original:
                        namespace.bmm_with_supported_strides = self._extern_bmm_alias_original
                    else:
                        delattr(namespace, "bmm_with_supported_strides")
            finally:
                self._extern_bmm_namespace = None
                self._extern_bmm_original = None
                self._extern_bmm_wrapper = None
                self._extern_bmm_had_original = False
                self._extern_bmm_alias_original = None
                self._extern_bmm_alias_had_original = False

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
        edge_frame: Any,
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
            or edge_frame.shape != (capacity,)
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
        expected_frame = edge_src[:edges] // int(batch.fields["atype"].shape[1])
        if (
            not torch.equal(edge_frame[:edges], expected_frame)
            or (capacity > edges and bool(torch.any(edge_frame[edges:] != 0)))
        ):
            raise ValueError("FrameStore edge_frame does not match frame-major CSR rows")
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

    def _musa_aot_compile_context(self):
        if self.device.type != "musa":
            return nullcontext()
        try:
            from torch._functorch import config as functorch_config
        except ImportError as exc:
            raise CSRGraphUnsupported(
                "MUSA compiled lower requires the AOTAutograd donated-buffer compatibility hook"
            ) from exc
        if not callable(getattr(functorch_config, "patch", None)) or not hasattr(
            functorch_config, "donated_buffer"
        ):
            raise CSRGraphUnsupported(
                "MUSA compiled lower cannot disable AOTAutograd donated buffers"
            )
        return functorch_config.patch(donated_buffer=False)

    def backward(self, loss: Any, *, retain_graph: bool = False) -> None:
        """Run backward under the MUSA AOT buffer policy used by graph replay."""
        with self._musa_aot_compile_context():
            loss.backward(retain_graph=retain_graph)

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
            input = self._normalize_bmm_operand(input)
            mat2 = self._normalize_bmm_operand(mat2)
            if out is None:
                return original_bmm(input, mat2)
            return original_bmm(input, mat2, out=out)

        def matmul_with_supported_strides(input: Any, other: Any, *, out: Any = None):
            if getattr(input, "ndim", 0) >= 2 and getattr(other, "ndim", 0) >= 2:
                input = self._normalize_bmm_operand(input)
                other = self._normalize_bmm_operand(other)
            if out is None:
                return original_matmul(input, other)
            return original_matmul(input, other, out=out)

        # The trace bakes the metadata view/materialization into compiled BMM
        # operands; restore the process-global functions immediately afterwards.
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
        if self.compile_graph and self.device.type == "musa":
            self._install_extern_bmm_compat()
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
        if topologies:
            from deepmd.dpmodel.utils.neighbor_graph import flatten_topologies

            topology_values = flatten_topologies(topologies)
        else:
            topology_values = ()
        edge_leaf = edge_vec.detach().requires_grad_(True)
        spin = inputs["spin"]
        if spin is not None:
            spin = spin.detach().requires_grad_(True)
        # The DeePMD helper creates the AOTAutograd wrapper lazily; the first
        # execution may compile its forward/backward graph. Keep both wrapper
        # construction and that first call inside the config override.
        with self._musa_aot_compile_context():
            compiled = self._compiled_lower(inputs)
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
        edge_frame = torch.as_tensor(batch.edge_frame, device=self.device, dtype=torch.long)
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
                edge_frame,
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
            image = torch.bmm(
                shift.unsqueeze(1), box.index_select(0, edge_frame)
            ).squeeze(1)
        safe_center = edge_src.clamp(0, max(atype.numel() - 1, 0))
        safe_neighbor = col_idx.clamp(0, max(atype.numel() - 1, 0))
        # Translate the neighbor first, then subtract the center, matching the
        # ghost-coordinate arithmetic DeePMD's own graph builder uses. The two
        # associations are algebraically identical but differ by ~1e-6 in FP32,
        # which the second-order force gradient amplifies.
        edge_vec = (
            coord.index_select(0, safe_neighbor) + image
        ) - coord.index_select(0, safe_center)
        edge_vec = edge_vec * mask[:, None].to(dtype=edge_vec.dtype)
        edge_index = torch.stack((safe_neighbor, safe_center), dim=0)
        atomic_model = self.model.atomic_model
        pair_excl = getattr(atomic_model, "pair_excl", None)
        topology_builder = getattr(atomic_model, "build_topologies", None)
        topology_entry = self._topology_cache.get(batch_key)
        if topology_entry is not None and topology_entry[0] is batch:
            topologies = topology_entry[1]
        else:
            topologies = (
                topology_builder(coord.detach(), n_node, box, atype=atype, pair_excl=pair_excl)
                if callable(topology_builder)
                else None
            )
            self._topology_cache[batch_key] = (batch, topologies)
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
            with self._csr_force_context():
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
        with self._csr_force_context():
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

    def training_loss(
        self,
        prediction: Mapping[str, Any],
        batch: Any,
        *,
        find_energy: bool = True,
        find_force: bool = True,
    ):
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
        labels["find_energy"] = float(find_energy)
        labels["find_force"] = float(find_force)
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
