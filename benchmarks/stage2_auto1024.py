#!/usr/bin/env python3
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Benchmark a real CSR-aware DPA adapter on an S5000 MUSA device.

Adapter contract (module:function): factory(device=...) returns an object with
``forward_csr_batch(batch)``, ``forward_native_batch(fields, n_node=...)``,
``training_loss(prediction, batch)``, ``zero_grad(set_to_none=True)``,
``parameters()``, and ``parameter_map`` containing the full ``T`` tensor with
119 rows. Both paths use the same model weights and loss. The benchmark times
forward, backward, gradient production and the verified native optimizer step.
Graph mode captures a fixed-bucket forward/loss/backward graph and applies the
native HybridMuon update eagerly so its Python-owned state advances correctly.

Each NPZ contains at least ``atype``, ``coord``, ``cell``, ``energy``,
``force``, ``row_ptr`` (frames x nodes+1), ``edge_offsets`` (frames+1),
``col_idx`` and ``shift``. CSR columns are local to each frame.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import copy
import dataclasses
import gc
import importlib
import json
import statistics
import sys
import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from deepmd_musa_ext.nano.frame_store import CSRFrame, FrameStore

MUSA_GRAPH_CAPTURE_ERROR_MODE = "thread_local"
_LIVE_MUSA_GRAPHS: list[Any] = []


def _factory(spec: str, *, device: Any, config_path: Path | None):
    module_name, separator, name = spec.partition(":")
    if not separator or not module_name or not name:
        raise ValueError("adapter must be written as importable.module:factory")
    factory = getattr(importlib.import_module(module_name), name)
    if not callable(factory):
        raise TypeError("adapter factory is not callable")
    kwargs = {"device": device}
    if config_path is not None:
        kwargs["config_path"] = str(config_path)
    return factory(**kwargs)


def _load_store(path: Path, expected_atoms: int, device: Any):
    with np.load(path, allow_pickle=False) as archive:
        required = {"atype", "coord", "cell", "energy", "force", "row_ptr", "edge_offsets", "col_idx", "shift"}
        missing = required.difference(archive.files)
        if missing:
            raise ValueError(f"{path}: missing arrays {sorted(missing)}")
        arrays = {name: archive[name] for name in archive.files}
    atype = arrays["atype"]
    if atype.ndim != 2 or atype.shape[1] != expected_atoms:
        raise ValueError(f"{path}: expected fixed frames with {expected_atoms} atoms")
    nframes = atype.shape[0]
    row_ptrs = arrays["row_ptr"]
    offsets = arrays["edge_offsets"]
    columns = arrays["col_idx"]
    shifts = arrays["shift"]
    if (
        row_ptrs.shape != (nframes, expected_atoms + 1)
        or offsets.shape != (nframes + 1,)
        or offsets[0] != 0
        or offsets[-1] != len(columns)
        or len(shifts) != len(columns)
        or np.any(offsets[1:] < offsets[:-1])
    ):
        raise ValueError(f"{path}: malformed packed CSR arrays")
    csr_frames = []
    for index in range(nframes):
        begin, end = map(int, offsets[index : index + 2])
        row = np.asarray(row_ptrs[index])
        if row[0] != 0 or row[-1] != end - begin:
            raise ValueError(f"{path}: inconsistent CSR endpoint at frame {index}")
        csr_frames.append(CSRFrame(row, columns[begin:end], shifts[begin:end]))
    fields = {
        name: value
        for name, value in arrays.items()
        if name not in {"row_ptr", "edge_offsets", "col_idx", "shift"}
    }
    return FrameStore(fields, csr_frames, device=device)


def _max_diff(left: Any, right: Any, torch: Any) -> float:
    if left.shape != right.shape:
        raise ValueError(f"native/CSR output shape mismatch: {left.shape} != {right.shape}")
    value = torch.max(torch.abs(left.detach() - right.detach()))
    return float(value.item())


def _forward(adapter: Any, mode: str, batch: Any):
    if mode == "csr":
        return adapter.forward_csr_batch(batch)
    return adapter.forward_native_batch(batch.fields, n_node=batch.n_node)


def _training_loss(adapter: Any, prediction: Any, batch: Any, component: str):
    if component == "combined":
        return adapter.training_loss(prediction, batch)
    return adapter.training_loss(
        prediction,
        batch,
        find_energy=component == "energy",
        find_force=component == "force",
    )


@contextmanager
def _capture_safe_loss_metrics(adapter: Any):
    """Avoid display-only device scalar creation while capturing a loss graph."""
    loss = getattr(adapter, "loss", None)
    original = getattr(loss, "display_if_exist", None)
    if not callable(original):
        yield
        return

    def return_metric(value: Any, _find_property: Any):
        # `display_if_exist` only fills the unused metrics dictionary. Training
        # objective terms keep their original find-property flags and formulas.
        return value

    loss.display_if_exist = return_metric
    try:
        yield
    finally:
        loss.display_if_exist = original


def _measure(
    torch: Any,
    adapter: Any,
    mode: str,
    batch: Any,
    warmup: int,
    steps: int,
    *,
    optimizer_step: bool,
    loss_component: str,
):
    samples = []
    for step in range(warmup + steps):
        adapter.zero_grad(set_to_none=True)
        started = time.perf_counter()
        prediction = _forward(adapter, mode, batch)
        loss = _training_loss(adapter, prediction, batch, loss_component)
        if not isinstance(loss, torch.Tensor) or loss.ndim != 0:
            raise TypeError("training_loss must return one scalar tensor")
        loss.backward()
        if optimizer_step:
            adapter.optimizer.step()
        torch.musa.synchronize()
        elapsed = time.perf_counter() - started
        if step >= warmup:
            samples.append(elapsed)
    return statistics.median(samples)


def _measure_musa_graph(
    torch: Any,
    adapter: Any,
    batch: Any,
    steps: int,
    *,
    warmup: int,
    optimizer_step: bool,
    loss_component: str,
    debug: bool = False,
) -> tuple[float, float, dict[str, Any]]:
    """Capture one forward/backward graph for this fixed-shape E bucket."""
    if not hasattr(torch.musa, "MUSAGraph") or not hasattr(torch.musa, "graph"):
        eager = _measure(
            torch, adapter, "csr", batch, warmup, steps,
            optimizer_step=optimizer_step, loss_component=loss_component,
        )
        return eager, 0.0, {
            "status": "eager-fallback",
            "reason": "installed MUSA runtime does not expose MUSAGraph capture",
            "capture_count": 0,
            "replay_count": 0,
        }
    device = batch.fields["coord"].device
    try:
        from torch_musa.musa_graph.graphs import is_current_stream_capturing
    except ImportError:
        eager = _measure(
            torch, adapter, "csr", batch, warmup, steps,
            optimizer_step=optimizer_step, loss_component=loss_component,
        )
        return eager, 0.0, {
            "status": "eager-fallback",
            "reason": "MUSA capture-state probe is unavailable",
            "capture_count": 0,
            "replay_count": 0,
        }

    static_batch = _static_device_batch(torch, batch, device)
    params = tuple(adapter.parameters())
    side = torch.musa.Stream(device=device)
    side.wait_stream(torch.musa.current_stream(device))
    if debug:
        print("MUSAGraph phase=static-buffers-ready", file=sys.stderr, flush=True)

    def train_step(*, apply_optimizer: bool):
        adapter.zero_grad(set_to_none=False)
        prediction = _forward(adapter, "csr", static_batch)
        loss = _training_loss(adapter, prediction, static_batch, loss_component)
        if not isinstance(loss, torch.Tensor) or loss.ndim != 0:
            raise TypeError("training_loss must return one scalar tensor")
        backward = getattr(adapter, "backward", None)
        if callable(backward):
            backward(loss)
        else:
            loss.backward()
        if apply_optimizer and optimizer_step:
            adapter.optimizer.step()

    initial_state = _snapshot_train_state(adapter)
    try:
        adapter.zero_grad(set_to_none=True)
        with torch.musa.stream(side):
            for _ in range(warmup):
                adapter.zero_grad(set_to_none=True)
                _copy_device_batch(torch, static_batch, batch)
                train_step(apply_optimizer=True)
                torch.musa.synchronize(device)
                if debug:
                    print("MUSAGraph phase=warmup-complete", file=sys.stderr, flush=True)
            for parameter in params:
                if parameter.grad is None:
                    raise RuntimeError("MUSAGraph warmup did not populate every param.grad")
                parameter.grad.zero_()
            side.synchronize()

            graph = torch.musa.MUSAGraph()
            capture_started = time.perf_counter()
            if debug:
                print("MUSAGraph phase=before-capture", file=sys.stderr, flush=True)
            try:
                with _capture_safe_loss_metrics(adapter):
                    with torch.musa.graph(
                        graph,
                        stream=side,
                        capture_error_mode=MUSA_GRAPH_CAPTURE_ERROR_MODE,
                    ):
                        # Keep HybridMuon's Python-owned bias powers live and
                        # update them natively after each captured backward replay.
                        train_step(apply_optimizer=False)
                if debug:
                    print("MUSAGraph phase=capture-ended", file=sys.stderr, flush=True)
                if bool(is_current_stream_capturing()):
                    raise RuntimeError("MUSAGraph returned with stream capture still active")
                side.synchronize()
                if debug:
                    print("MUSAGraph phase=capture-synchronized", file=sys.stderr, flush=True)
            except Exception as exc:
                capture_seconds = time.perf_counter() - capture_started
                if debug:
                    print(
                        f"MUSAGraph capture failed; restoring train state before eager fallback: {exc}",
                        file=sys.stderr,
                    )
                    traceback.print_exc()
                if bool(is_current_stream_capturing()):
                    raise RuntimeError(
                        "capture failed and the MUSA stream is still capturing; refusing unsafe fallback"
                    ) from exc
                side.synchronize()
                del graph
                _restore_train_state(adapter, initial_state)
                eager = _measure(
                    torch, adapter, "csr", batch, warmup, steps,
                    optimizer_step=optimizer_step, loss_component=loss_component,
                )
                return eager, capture_seconds, {
                    "status": "eager-fallback",
                    "reason": f"{type(exc).__name__}: {exc}",
                    "capture_count": 1,
                    "replay_count": 0,
                }

            capture_seconds = time.perf_counter() - capture_started
            samples = []
            for step in range(steps):
                _copy_device_batch(torch, static_batch, batch)
                step_started = time.perf_counter()
                graph.replay()
                if optimizer_step:
                    adapter.optimizer.step()
                side.synchronize()
                samples.append(time.perf_counter() - step_started)
                if debug:
                    print(f"MUSAGraph phase=replay-{step + 1}", file=sys.stderr, flush=True)
                if step == 0:
                    if any(parameter.grad is None for parameter in params):
                        raise RuntimeError("graph replay did not write all native param.grad buffers")
                    if any(not bool(torch.isfinite(parameter.grad).all()) for parameter in params):
                        raise FloatingPointError("graph replay produced a nonfinite param.grad")
            if debug:
                print(
                    f"MUSAGraph bucket replayed {steps} forward/backward steps from one capture; "
                    f"native optimizer; capture={capture_seconds:.6f}s",
                    flush=True,
                )
            # Keep each bucket graph alive until the benchmark process has
            # written its receipt. Some MUSA builds fault when the graph
            # handle is destroyed immediately after its final replay.
            _LIVE_MUSA_GRAPHS.append(graph)
            return statistics.median(samples), capture_seconds, {
                "status": "captured-replayed",
                "capture_count": 1,
                "replay_count": steps,
                "replay_fraction": 1.0,
                "graph_hit_rate": steps / (steps + 1),
                "capture_error_mode": MUSA_GRAPH_CAPTURE_ERROR_MODE,
                "static_input_buffer_count": _count_batch_tensors(static_batch, torch),
            }
    finally:
        # The warmup and every replay have been synchronized already. Avoid
        # a second teardown sync on MUSA graph streams; the caller restores
        # model/optimizer state and clears gradients after timing.
        del side


def _static_device_batch(torch: Any, batch: Any, device: Any):
    fields = {
        key: None if value is None else torch.as_tensor(value, device=device).detach().clone()
        for key, value in batch.fields.items()
    }
    updates = {"fields": fields}
    for name in (
        "frame_ids", "n_node", "row_ptr", "edge_src", "edge_frame", "col_idx",
        "shift", "edge_mask", "destination_order", "destination_row_ptr",
        "source_order", "source_row_ptr",
    ):
        value = getattr(batch, name)
        updates[name] = torch.as_tensor(value, device=device).detach().clone()
    return dataclasses.replace(batch, **updates)


def _copy_device_batch(torch: Any, target: Any, source: Any) -> None:
    for key, destination in target.fields.items():
        if destination is None:
            if source.fields[key] is not None:
                raise ValueError(f"fixed graph field {key!r} changed from None")
            continue
        value = torch.as_tensor(source.fields[key], device=destination.device, dtype=destination.dtype)
        if value.shape != destination.shape:
            raise ValueError(f"fixed graph field {key!r} changed shape")
        destination.copy_(value)
    for name in (
        "frame_ids", "n_node", "row_ptr", "edge_src", "edge_frame", "col_idx",
        "shift", "edge_mask", "destination_order", "destination_row_ptr",
        "source_order", "source_row_ptr",
    ):
        destination = getattr(target, name)
        value = torch.as_tensor(
            getattr(source, name), device=destination.device, dtype=destination.dtype
        )
        if value.shape != destination.shape:
            raise ValueError(f"fixed graph buffer {name!r} changed shape")
        destination.copy_(value)


def _count_batch_tensors(batch: Any, torch: Any) -> int:
    values = list(batch.fields.values()) + [
        getattr(batch, name)
        for name in (
            "frame_ids", "n_node", "row_ptr", "edge_src", "edge_frame", "col_idx",
            "shift", "edge_mask", "destination_order", "destination_row_ptr",
            "source_order", "source_row_ptr",
        )
    ]
    return sum(1 for value in values if torch.is_tensor(value))


def _gradients(adapter: Any, *, expected_count: int = 17) -> dict[str, Any]:
    import torch

    gradients = {}
    for name, parameter in adapter.parameter_map.items():
        gradient = parameter.grad
        if gradient is None:
            raise RuntimeError(f"{name} did not receive param.grad")
        if not bool(torch.isfinite(gradient).all()):
            raise FloatingPointError(f"{name} produced a nonfinite param.grad")
        gradients[name] = gradient.detach().float().cpu().clone()
    if len(gradients) != expected_count:
        raise RuntimeError(f"expected {expected_count} parameter gradients, got {len(gradients)}")
    return gradients


def _compare_gradients(left: dict[str, Any], right: dict[str, Any]) -> dict[str, Any]:
    if set(left) != set(right):
        raise ValueError("native and CSR parameter gradient names differ")
    deltas = []
    per_parameter = {}
    for name in left:
        if left[name].shape != right[name].shape:
            raise ValueError(f"native and CSR gradient shape differs for {name}")
        delta = (right[name] - left[name]).reshape(-1)
        deltas.append(delta)
        per_parameter[name] = {
            "max_abs_difference": float(delta.abs().max().item()),
            "rms_difference": float(delta.square().mean().sqrt().item()),
            "reference_rms": float(left[name].reshape(-1).square().mean().sqrt().item()),
        }
    joined = __import__("torch").cat(deltas)
    return {
        "parameter_tensors": len(left),
        "max_abs_difference": float(joined.abs().max().item()),
        "rms_difference": float(joined.square().mean().sqrt().item()),
        "elements": int(joined.numel()),
        "per_parameter": per_parameter,
    }


def _snapshot_train_state(adapter: Any):
    model_state = {
        name: value.detach().clone()
        for name, value in adapter.model.state_dict().items()
    }
    optimizer_state = (
        copy.deepcopy(adapter.optimizer.state_dict())
        if adapter.optimizer is not None
        else None
    )
    return model_state, optimizer_state


def _restore_train_state(adapter: Any, snapshot: Any) -> None:
    model_state, optimizer_state = snapshot
    adapter.model.load_state_dict(model_state, strict=True)
    if optimizer_state is not None:
        adapter.optimizer.load_state_dict(copy.deepcopy(optimizer_state))
    adapter.zero_grad(set_to_none=True)


def run(args: argparse.Namespace) -> dict[str, Any]:
    import torch

    device = torch.device(args.device)
    if device.type != "musa" or not hasattr(torch, "musa") or not torch.musa.is_available():
        raise RuntimeError("this benchmark must run on a MUSA S5000 device")
    torch.musa.set_device(device)
    adapter = _factory(args.adapter, device=device, config_path=args.adapter_config)
    try:
        return _run_with_adapter(args, device, torch, adapter)
    finally:
        close = getattr(adapter, "close", None)
        if callable(close):
            close()


def _run_with_adapter(
    args: argparse.Namespace, device: Any, torch: Any, adapter: Any
) -> dict[str, Any]:
    required_methods = (
        "forward_csr_batch", "forward_native_batch", "training_loss",
        "zero_grad", "parameters",
    )
    if any(not callable(getattr(adapter, name, None)) for name in required_methods):
        raise TypeError("adapter does not implement the complete Stage 2 benchmark contract")
    param_map = getattr(adapter, "parameter_map", None)
    if not isinstance(param_map, dict) or "T" not in param_map or len(param_map) != 17:
        raise TypeError("adapter.parameter_map must expose all 17 native trainable parameters, including T")
    table = param_map["T"]
    if table.ndim != 2 or int(table.shape[0]) != 119:
        raise ValueError("parameter_map['T'] must retain all 119 rows")
    optimizer_receipt = getattr(adapter, "optimizer_receipt", None)
    optimizer_compatible = isinstance(optimizer_receipt, dict) and (
        optimizer_receipt.get("name") == "HybridMuonOptimizer"
        and optimizer_receipt.get("parameter_tensors") == 17
        and optimizer_receipt.get("same_parameters") is True
    )
    if not optimizer_compatible and not args.allow_missing_hybrid_muon:
        raise TypeError("adapter must verify native HybridMuon owns the exact 17 model parameters")
    if args.input_108 is None and args.input_72 is None:
        raise ValueError("supply --input-108, --input-72, or both")
    initial_state = _snapshot_train_state(adapter)
    optimizer_step_status = (
        "SKIPPED_BACKWARD_ONLY" if optimizer_compatible and args.backward_only
        else "NOT_CONFIGURED"
    )
    optimizer_step_error = None
    if optimizer_compatible and not args.backward_only:
        probe_path = args.input_108 or args.input_72
        probe_natoms = 108 if args.input_108 is not None else 72
        probe_frames = 10 if probe_natoms == 108 else 15
        probe_store = _load_store(probe_path, probe_natoms, device)
        probe_batch = probe_store.assemble(range(probe_frames))
        try:
            adapter.zero_grad(set_to_none=True)
            params_before = [parameter.detach().clone() for parameter in adapter.parameters()]
            probe_prediction = _forward(adapter, "csr", probe_batch)
            adapter.training_loss(probe_prediction, probe_batch).backward()
            adapter.optimizer.step()
            torch.musa.synchronize()
            if not any(
                not torch.equal(before, parameter.detach())
                for before, parameter in zip(params_before, adapter.parameters())
            ):
                raise RuntimeError("native HybridMuon step did not update any model parameter")
            optimizer_step_status = "PASS"
        except Exception as exc:
            optimizer_step_status = "FAIL"
            optimizer_step_error = f"{type(exc).__name__}: {exc}"
        finally:
            _restore_train_state(adapter, initial_state)
    include_optimizer_step = optimizer_step_status == "PASS" and not args.backward_only

    cases = ((108, args.input_108), (72, args.input_72))
    results = []
    for natoms, path in cases:
        if path is None:
            continue
        nframes = 10 if natoms == 108 else 15
        store = _load_store(path, natoms, device)
        if store.nframes < nframes:
            raise ValueError(f"{path}: need at least {nframes} prebuilt frames")
        aligned_batch = store.assemble(range(nframes))
        batch = (
            store.assemble(range(nframes), edge_bucket=aligned_batch.edge_count)
            if args.edge_bucket_mode == "exact"
            else aligned_batch
        )
        if batch.atom_count != 1080 or len(batch.n_node) != nframes:
            raise ValueError("auto:1024 batch assembly changed its native node count")

        _restore_train_state(adapter, initial_state)
        native_out = adapter.forward_native_batch(batch.fields, n_node=batch.n_node)
        _restore_train_state(adapter, initial_state)
        csr_out = adapter.forward_csr_batch(batch)
        if not isinstance(native_out, dict) or not isinstance(csr_out, dict):
            raise TypeError("both forward paths must return an energy/force mapping")
        for key in ("energy", "force"):
            if key not in native_out or key not in csr_out:
                raise ValueError(f"both paths must return {key!r}")
        output_diff = {
            key: _max_diff(native_out[key], csr_out[key], torch)
            for key in ("energy", "force")
        }

        _restore_train_state(adapter, initial_state)
        native_prediction = _forward(adapter, "native", batch)
        native_loss = _training_loss(adapter, native_prediction, batch, args.loss_component)
        native_loss.backward()
        torch.musa.synchronize()
        native_gradients = _gradients(adapter)

        _restore_train_state(adapter, initial_state)
        csr_prediction = _forward(adapter, "csr", batch)
        csr_loss = _training_loss(adapter, csr_prediction, batch, args.loss_component)
        csr_loss.backward()
        torch.musa.synchronize()
        csr_gradients = _gradients(adapter)
        gradient_diff = _compare_gradients(native_gradients, csr_gradients)
        if tuple(table.grad.shape) != tuple(table.shape):
            raise RuntimeError("CSR path did not produce the full 119-row T param.grad")
        native_loss_value = float(native_loss.detach().item())
        csr_loss_value = float(csr_loss.detach().item())

        # The graph capture follows the eager correctness probes. Release their
        # saved activations and output tensors before reserving a graph pool.
        del (
            native_out,
            csr_out,
            native_prediction,
            csr_prediction,
            native_loss,
            csr_loss,
            native_gradients,
            csr_gradients,
        )
        gc.collect()
        torch.musa.synchronize(device)
        torch.musa.empty_cache()

        _restore_train_state(adapter, initial_state)
        native_seconds = _measure(
            torch, adapter, "native", batch, args.warmup, args.steps,
            optimizer_step=include_optimizer_step,
            loss_component=args.loss_component,
        )
        _restore_train_state(adapter, initial_state)
        graph_capture_seconds = None
        if args.musa_graph:
            csr_seconds, graph_capture_seconds, graph_receipt = _measure_musa_graph(
                torch, adapter, batch, args.steps,
                warmup=args.warmup,
                optimizer_step=include_optimizer_step,
                loss_component=args.loss_component,
                debug=args.debug_traceback,
            )
        else:
            csr_seconds = _measure(
                torch, adapter, "csr", batch, args.warmup, args.steps,
                optimizer_step=include_optimizer_step,
                loss_component=args.loss_component,
            )
            graph_receipt = {"status": "not-requested", "capture_count": 0, "replay_count": 0}
        _restore_train_state(adapter, initial_state)
        atoms = batch.atom_count
        csr_rate = atoms / csr_seconds
        native_rate = atoms / native_seconds
        results.append({
            "bucket": f"{nframes}x{natoms}",
            "frames": nframes,
            "atoms": atoms,
            "valid_edges": batch.edge_count,
            "edge_bucket": batch.edge_bucket,
            "native_forward_backward_atoms_per_s": native_rate,
            "csr_forward_backward_atoms_per_s": csr_rate,
            "same_device_speedup": csr_rate / native_rate,
            "external_e_baseline_atoms_per_s": args.baseline_atoms_per_second,
            "speedup_vs_external_e_baseline": csr_rate / args.baseline_atoms_per_second,
            "hybrid_muon_baseline_atoms_per_s": args.hybrid_muon_baseline_atoms_per_second,
            "speedup_vs_hybrid_muon_baseline": (
                csr_rate / args.hybrid_muon_baseline_atoms_per_second
            ),
            "max_abs_output_difference": output_diff,
            "native_loss": native_loss_value,
            "csr_loss": csr_loss_value,
            "loss_abs_difference": abs(csr_loss_value - native_loss_value),
            "gradient_comparison": gradient_diff,
            "gradient_atol": args.gradient_atol,
            "gradient_gate": "PASS" if gradient_diff["max_abs_difference"] < args.gradient_atol else "FAIL",
            "optimizer_step_included": include_optimizer_step,
            "musa_graph": bool(args.musa_graph),
            "graph_capture_seconds": graph_capture_seconds,
            "musa_graph_scope": graph_receipt["status"] if args.musa_graph else None,
            "graph_reuse": graph_receipt if args.musa_graph else None,
            "graph_capture_included_in_csr_time": False,
            "edge_bucket_mode": args.edge_bucket_mode,
            "loss_component": args.loss_component,
            "bmm_stride_fixes": list(getattr(adapter, "_bmm_stride_fixes", ())),
        })

    if not results:
        raise ValueError("supply --input-108, --input-72, or both")
    passed = all(
        row["speedup_vs_external_e_baseline"] >= args.target_speedup
        and row["gradient_gate"] == "PASS"
        and (
            not args.musa_graph
            or (
                row["graph_reuse"]["status"] == "captured-replayed"
                and row["graph_reuse"].get("replay_fraction") == 1.0
                and row["graph_reuse"].get("replay_count", 0) > 0
                and row["graph_reuse"].get("graph_hit_rate", 0.0) > 0.9
            )
        )
        for row in results
    ) and optimizer_compatible and optimizer_step_status == "PASS"
    return {
        "device": str(device),
        "csr_execution": (
            "compiled_graph_lower" if bool(getattr(adapter, "compile_graph", False))
            else "eager_graph_lower"
        ),
        "csr_launch": (
            "one_forward_backward_MUSAGraph_per_fixed_bucket+native_HybridMuon"
            if args.musa_graph else "eager"
        ),
        "torch_version": torch.__version__,
        "adapter": args.adapter,
        "baseline_method": "R1-E native auto:1024 Adam and HybridMuon references",
        "baseline_atoms_per_second": args.baseline_atoms_per_second,
        "hybrid_muon_baseline_atoms_per_second": args.hybrid_muon_baseline_atoms_per_second,
        "target_speedup": args.target_speedup,
        "gradient_atol": args.gradient_atol,
        "loss_component": args.loss_component,
        "hybrid_muon_compatibility": {
            **(optimizer_receipt or {}),
            "native_ns5_receipt": getattr(
                getattr(adapter, "_hybridmuon_orthogonalizer", None), "receipt", None
            ),
            "status": (
                "PASS" if optimizer_compatible and optimizer_step_status == "PASS"
                else "FAIL" if optimizer_compatible else "UNAVAILABLE"
            ),
            "reason": None if optimizer_compatible else "native HybridMuon route API was not verified",
            "optimizer_step_executed": optimizer_step_status == "PASS",
            "optimizer_step_status": optimizer_step_status,
            "optimizer_step_error": optimizer_step_error,
            "gradient_handoff": "native full-shape param.grad",
        },
        "warmup_steps": args.warmup,
        "measured_steps": args.steps,
        "scope": (
            "same-process compiled CSR forward/backward MUSAGraph captured once per E bucket; steady-state timing includes fixed-buffer refresh, replay and native HybridMuon step"
            if include_optimizer_step and args.musa_graph
            else "same-process compiled CSR forward/backward MUSAGraph captured once per E bucket; steady-state timing includes fixed-buffer refresh and replay"
            if args.musa_graph
            else "same-process model forward + training loss + backward + HybridMuon step"
            if include_optimizer_step
            else "same-process model forward + training loss + backward"
        ),
        "results": results,
        "target_gate": "PASS" if passed else "FAIL",
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter", required=True, help="importable.module:factory")
    parser.add_argument("--adapter-config", type=Path, help="DeePMD model/loss JSON consumed by the adapter factory")
    parser.add_argument("--input-108", type=Path, help="A01 108-atom frame/CSR NPZ")
    parser.add_argument("--input-72", type=Path, help="A01 72-atom frame/CSR NPZ")
    parser.add_argument("--device", default="musa:0")
    parser.add_argument("--baseline-atoms-per-second", type=float, default=7900.0)
    parser.add_argument("--hybrid-muon-baseline-atoms-per-second", type=float, default=12611.0)
    parser.add_argument("--target-speedup", type=float, default=5.0)
    parser.add_argument("--gradient-atol", type=float, default=1.0e-5)
    parser.add_argument(
        "--edge-bucket-mode", choices=("aligned", "exact"), default="aligned",
        help="use the normal aligned E bucket or disable E padding for gradient diagnosis",
    )
    parser.add_argument(
        "--backward-only", action="store_true",
        help="benchmark forward/backward without including the configured optimizer step",
    )
    parser.add_argument(
        "--musa-graph", action="store_true",
        help="capture each fixed CSR E bucket's forward/loss/backward once; run native optimizer.step eagerly after each replay",
    )
    parser.add_argument(
        "--debug-traceback", action="store_true",
        help="print a traceback when a benchmark path raises",
    )
    parser.add_argument(
        "--loss-component", choices=("combined", "energy", "force"), default="combined",
        help="select native EnergyLoss terms for gradient diagnosis; combined is the training objective",
    )
    parser.add_argument(
        "--allow-missing-hybrid-muon",
        action="store_true",
        help="run diagnostic throughput/gradient comparison while marking the optimizer gate failed",
    )
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--output", type=Path, default=Path("stage2-auto1024-result.json"))
    args = parser.parse_args(argv)
    if (args.steps < 1 or args.warmup < 0 or args.baseline_atoms_per_second <= 0
            or args.hybrid_muon_baseline_atoms_per_second <= 0
            or args.target_speedup <= 0 or args.gradient_atol <= 0):
        parser.error("steps, baseline, target and gradient tolerance must be positive; warmup cannot be negative")
    try:
        result = run(args)
    except Exception as exc:
        if args.debug_traceback:
            import traceback

            traceback.print_exc()
        print(f"Stage 2 benchmark blocked: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    for row in result["results"]:
        print(
            f"{row['bucket']} CSR={row['csr_forward_backward_atoms_per_s']:.1f} atoms/s "
            f"native={row['native_forward_backward_atoms_per_s']:.1f} atoms/s "
            f"same-device={row['same_device_speedup']:.2f}x "
            f"E-baseline={row['speedup_vs_external_e_baseline']:.2f}x "
            f"HM-baseline={row['speedup_vs_hybrid_muon_baseline']:.2f}x "
            f"valid_E={row['valid_edges']} bucket_E={row['edge_bucket']}"
        )
    print(f"target {result['target_speedup']:.1f}x: {result['target_gate']}; report={args.output}")
    return 0 if result["target_gate"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
