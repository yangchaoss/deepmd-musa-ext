# SPDX-License-Identifier: LGPL-3.0-or-later
"""Opt-in training provider for the validated single-device FP32 Nano recipe."""

from __future__ import annotations

import os
import threading
from contextlib import contextmanager
from typing import Any

from .assets import load_abi, runtime_root

_SETTINGS = {"DPA4C_TF_MODE": "2", "DPA4C_FHFF_ON": "0", "NANO_DEVICE_RECIPE": "1"}


@contextmanager
def _settings():
    """Scope kernel settings to this process's selected single training loop."""
    missing = [key for key in _SETTINGS if key not in os.environ]
    try:
        for key in missing:
            os.environ[key] = _SETTINGS[key]
        yield
    finally:
        for key in missing:
            os.environ.pop(key, None)


def check_request(t: Any, config: dict[str, Any]) -> str | None:
    training = config["training"]
    if t.is_distributed or t.multi_task or t.sharding.enabled:
        return "distributed, multi-task or sharded training"
    if threading.current_thread() is not threading.main_thread():
        return "requires the main thread for signal handling"
    if type(training.get("seed")) is not int:
        return "a fixed training seed is required"
    if any(
        (training.get(k) or {}).get("batch_size") != 1
        for k in ("training_data", "validation_data")
    ):
        return "requires training and validation batch_size=1"
    if any(
        getattr(t, name, None) is not None
        for name in ("full_validator", "ema_full_validator")
    ):
        return "periodic full validation is not supported"
    if getattr(t, "metric_accumulator", None) is not None:
        return "averaged display metrics are not supported"
    if (training.get("training_data") or {}).get("min_pair_dist", 0) > 0:
        return "pair-distance frame filtering is not supported"
    if t.change_bias_after_training or t.enable_tf32:
        return "post-training bias adjustment or TF32"
    if training.get("acceleration") or training.get(
        "neighbor_graph_method", "auto"
    ) not in ("auto", "dense"):
        return "incompatible accelerator or neighbor provider"
    owner = os.getenv("DP_NANO_OPTIMIZER", "device")
    kind = (config.get("optimizer") or {}).get("type", "Adam").lower()
    if owner not in ("device", "native", "native_report", "live"):
        return "DP_NANO_OPTIMIZER must be device, native, native_report or live"
    if owner == "live" and (
        training.get("execution_engine") != "fast_nano"
        or kind != "adam"
        or t.enable_ema
        or t.model_ema is not None
        or t.gradient_max_norm > 0
    ):
        return "live state requires explicit fast_nano and plain Adam without clipping or EMA"
    if owner in ("native", "native_report"):
        if training.get("execution_engine") != "fast_nano":
            return "native gradient experiments require explicit fast_nano"
        if owner == "native_report" and (
            t.enable_ema or t.model_ema is not None or t.gradient_max_norm > 0
        ):
            return "graph reporting requires plain Adam without clipping or EMA"
        if kind == "hybridmuon":
            return "HybridMuon failed independent update and restart tolerances"
        if kind != "adam":
            return "unsupported native optimizer"
        if not callable(getattr(t, "apply_gradients", None)):
            return "missing Trainer.apply_gradients"
        if t.trainer_config.disp_freq == 1:
            return "every step would require native reporting"
    elif kind != "adam":
        return "only plain Adam is supported"
    cfg = t.trainer_config
    if (
        not cfg.display_in_training
        or cfg.disp_freq < 1
        or not 0 <= cfg.start_step < cfg.num_steps
        or cfg.num_steps < 2
    ):
        return "invalid reporting interval or step range"
    if cfg.start_step and (
        not t.restart_training
        or not t._unwrapped.train_infos.get("nano_device_contract")
        or not t._unwrapped.train_infos.get("nano_frame_origin")
    ):
        return "checkpoint has no compatible Nano training contract"
    if any(os.getenv(k, v) != v for k, v in _SETTINGS.items()) or any(
        os.getenv(k) is not None
        for k in ("DPA4C_TF_POLISH_STOP", "DPA4C_NO_SCHED_FUSED")
    ):
        return "conflicting precision or scheduling overrides"
    if runtime_root() is None:
        return "install the MP31 runtime or set DP_NANO_KIT"
    return None


class NanoTrainingEngine:
    """Preflight the actual trainer. A failure after admission is terminal."""

    def unsupported_reason(self, trainer: Any, config: dict[str, Any]) -> str | None:
        reason = check_request(trainer, config)
        if reason:
            return reason
        import torch

        t = trainer
        native = os.getenv("DP_NANO_OPTIMIZER") in ("native", "native_report")
        if len(t.optimizer.param_groups) != 1:
            return "requires one native optimizer group"
        if type(t.optimizer) is not torch.optim.Adam:
            return "requires one native Adam group"
        if (
            type(t.scheduler) is not torch.optim.lr_scheduler.LambdaLR
            or t.scheduler.optimizer is not t.optimizer
        ):
            return "unsupported scheduler"
        group = t.optimizer.param_groups[0]
        if any(p.device.type != "musa" for p in group["params"]):
            return "requires a MUSA device"
        if (*group["betas"], group["eps"]) != (0.9, 0.999, 1e-8) or any(
            group.get(k, False)
            for k in (
                "weight_decay",
                "amsgrad",
                "maximize",
                "capturable",
                "differentiable",
                "fused",
            )
        ):
            return "unsupported Adam parameters"
        if os.getenv("DP_NANO_OPTIMIZER") == "live":
            from .live import verify

            try:
                verify(runtime_root() / "build" / "live")
            except FileNotFoundError:
                return "requires the verified live MP31 companion"
        special = t.enable_ema or t.model_ema is not None or t.gradient_max_norm > 0
        try:
            if native:
                from .native_grad import extract_spec as gradient_spec

                with _settings():
                    spec = gradient_spec(t)
            else:
                binding = load_abi(recipe=special)
        except FileNotFoundError:
            return "incomplete Nano runtime"
        if special and not native:
            from .recipe import extract_spec

            with _settings():
                try:
                    spec = extract_spec(t)
                except ValueError as exc:
                    return str(exc)
        elif not native:
            spec = binding._extract_dpa4c_spec(t)
        if not spec or spec["loss_obj"].intensive_ener_virial:
            return "requires DPA4C Nano with the energy/force MSE loss"
        params = spec["p_map"]
        if (
            params["T"].shape != (119, 8)
            or len(params) != 17
            or set(params.values()) != set(group["params"])
            or any(
                p.dtype != torch.float32
                or p.device != params["T"].device
                or not p.is_contiguous()
                for p in params.values()
            )
        ):
            return "incompatible 119-row FP32 parameter layout"
        key = spec["model_key"]
        if getattr(t, "min_pair_dist_by_task", {}).get(key, 0) > 0:
            return "pair-distance frame filtering is not supported"
        if t.valid_numb_batch_by_task[key] != 1:
            return "requires one validation batch per display"
        for mapping in (t.training_data_by_task, t.validation_data_by_task):
            data = mapping[key]
            if (
                data is None
                or getattr(data, "mixed_systems", False)
                or not getattr(data, "data_systems", None)
                or any(ds.modifier is not None for ds in data.data_systems)
                or any(b != 1 for b in data.batch_size)
            ):
                return "requires fixed-type, single-frame datasets without modifiers"
        return None

    def run(self, trainer: Any, config: dict[str, Any]) -> None:
        from .launch import execute

        native = os.getenv("DP_NANO_OPTIMIZER") in ("native", "native_report")
        with _settings():
            execute(
                trainer,
                seed=config["training"]["seed"],
                device_adam=not native,
                native_grad=native,
                close_data=False,
            )
