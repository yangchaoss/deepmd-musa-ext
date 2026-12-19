# SPDX-License-Identifier: LGPL-3.0-or-later
"""Private worker for a materialized kit, using DeepMD for initialization and I/O."""

import gc
import json
import os
import signal
import sys
import time
from pathlib import Path

import numpy as np

if __package__:
    from .assets import load_abi
    from .engine import NanoFastEngine

    a = load_abi()
else:
    import abi as a
    from engine import NanoFastEngine


def execute(
    trainer, *, seed=None, device_adam=None, close_data=True, native_grad=False
):
    cfg = trainer.trainer_config
    flag = os.environ.get("NANO_NATIVE_ADAM_START", "0")
    if flag not in ("0", "1"):
        raise ValueError("NANO_NATIVE_ADAM_START must be 0 or 1")
    device_flag = os.getenv("NANO_DEVICE_ADAM", "0")
    if device_flag not in ("0", "1"):
        raise ValueError("NANO_DEVICE_ADAM must be 0 or 1")
    use_device = device_flag == "1" if device_adam is None else device_adam
    updater = None
    if use_device:
        if __package__:
            from .stage1 import DeviceAdam, mark_checkpoint, restore_checkpoint
        else:
            from stage1 import DeviceAdam, mark_checkpoint, restore_checkpoint
    if native_grad and (use_device or flag == "1"):
        raise ValueError("incompatible optimizer owners")
    native_start = flag == "1" or use_device
    if native_start:
        if __package__:
            from . import adam_start
        else:
            import adam_start

        if (
            os.getenv("DPA4C_TF_MODE") != "2"
            or os.getenv("DPA4C_FHFF_ON") != "0"
            or os.getenv("DPA4C_TF_POLISH_STOP") is not None
        ):
            raise ValueError(
                "native start requires TF_MODE=2, FHFF_ON=0 and no polish override"
            )
    worker = NanoFastEngine(trainer)
    previous = signal.getsignal(signal.SIGTERM)
    stopped = False

    def stop(*_):
        nonlocal stopped
        stopped = True

    curve = None
    gc_on = gc.isenabled()
    try:
        worker.prepare(
            int(os.environ["NANO_SEED"]) if seed is None else seed,
            device_adam=use_device,
            native_grad=native_grad,
        )
        if native_grad:
            a.log.warning(
                "NanoFastEngine experimental native gradients optimizer=%s",
                type(trainer.optimizer).__name__,
            )
            if cfg.start_step:
                worker.gradients.restore()
        if use_device and cfg.start_step:
            restore_checkpoint(worker)
            updater = DeviceAdam(worker)
        trainer.lcurve_writer = a.LearningCurveWriter(trainer.training_tasks.keys)
        trainer.on_train_begin(trainer.training_tasks)
        curve = trainer._open_learning_curve()
        clock = a.TrainingTimer(
            start_step=worker.pos, num_steps=worker.n, disp_freq=cfg.disp_freq
        )
        signal.signal(signal.SIGTERM, stop)
        gc.collect()
        gc.disable()
        last_saved = -1
        while worker.pos < worker.n and not stopped:
            target = a._next_event_step(
                worker.pos, worker.n, cfg.disp_freq, cfg.save_freq, True
            )
            if native_start and worker.pos == 0:
                begin = time.monotonic()
                adam_start.first_report(worker)
                if use_device:
                    updater = DeviceAdam(worker)
                a.log.info(
                    "NanoFastEngine native_start=1 next_offset=%d handoff_s=%.6f",
                    worker.pos,
                    time.monotonic() - begin,
                )
            elif native_grad:
                worker.gradients.advance(min(target - worker.pos, 2000))
            elif updater is not None:
                updater.advance(min(target - worker.pos, 2000))
            else:
                worker.run_steps(min(target - worker.pos, 2000))
            i = worker.pos
            if updater is not None and i == worker.n:
                a.log.info(
                    "NanoFastEngine device_adam=1 scheduled_steps=%d commits=%d slots=%d",
                    updater.scheduled_steps,
                    updater.calls,
                    updater.slots,
                )
            if i in worker.val and native_grad:
                tr, va = worker.gradients.display
            elif i in worker.val:
                train, val = worker.evaluate()
                tr = {
                    "rmse_e": float(np.sqrt(max(0, train[0]))),
                    "rmse_f": float(np.sqrt(max(0, train[1]))),
                    "rmse": float(np.sqrt(max(0, train[2]))),
                }
                va = {
                    "rmse_e": float(val[0]),
                    "rmse_f": float(val[1]),
                    "rmse": float(np.sqrt(max(0, val[2]))),
                }
            if i in worker.val:
                row = {
                    "step": i,
                    "learning_rate": float(worker.lr[i - 1]),
                    "train_results": tr,
                    "valid_results": va,
                }
                trainer.lcurve_writer.log_results(**row)
                trainer._log_interval(clock.record(i))
                if curve is not None:
                    if not curve.tell():
                        trainer.lcurve_writer.write_header(
                            curve, train_results=tr, valid_results=va
                        )
                    trainer.lcurve_writer.write_row(curve, **row)
                a._flush_all_logs(curve)
            if (
                (cfg.save_freq > 0 and i % cfg.save_freq == 0)
                or i == worker.n
                or stopped
            ):
                if native_grad:
                    g = worker.gradients
                    a.log.info(
                        "NanoFastEngine native_grad launches=%d reports=%d step=%d scalar_clamps=%d",
                        g.launches,
                        g.reports,
                        i,
                        g.scalar_clamps,
                    )
                    g.checkpoint()
                elif updater is not None:
                    if updater.live:
                        a.log.info(
                            "NanoFastEngine live_state steps=%d tiles=%d commits=%d",
                            updater.live.count,
                            updater.live.tiles,
                            updater.calls,
                        )
                    mark_checkpoint(worker)
                    if worker.recipe:
                        with worker.recipe.guarded_save(updater):
                            trainer.save_checkpoint(i)
                    else:
                        trainer.save_checkpoint(i)
                else:
                    state = worker.export_state()
                    if native_start:
                        adam_start.sync_optimizer(worker, state)
                    trainer.save_checkpoint(i)
                    tmp = Path(f"nano-{i}.tmp.npz")
                    np.savez(tmp, **state)
                    tmp.replace(f"nano-{i}.npz")
                last_saved = i
        if stopped:
            raise SystemExit(143)
        if last_saved != worker.n:
            raise RuntimeError("missing final snapshot")
        if trainer.change_bias_after_training:
            trainer._change_bias_after_training()
            trainer.save_checkpoint(worker.n)
        trainer._log_average_step_time(clock)
    finally:
        if gc_on:
            gc.enable()
        signal.signal(signal.SIGTERM, previous)
        if curve is not None:
            curve.close()
        if updater is not None:
            updater.close()
        worker.close()
        if close_data:
            trainer._close_data_systems()
        a._flush_all_logs()


if __name__ == "__main__":
    from deepmd.main import main

    args = sys.argv[1:]
    resume = len(args) == 3 and args[0] == "--restart"
    if resume and os.getenv("NANO_DEVICE_ADAM") != "1":
        raise ValueError("restart requires NANO_DEVICE_ADAM=1")
    cfg, weights = args[1:] if resume else args
    os.environ.setdefault(
        "NANO_SEED", str(json.loads(Path(cfg).read_text())["training"]["seed"])
    )
    sys.argv = [
        "dp",
        "--pt-expt",
        "train",
        cfg,
        "--restart" if resume else "--finetune",
        weights,
        "--skip-neighbor-stat",
    ]
    previous = a.Trainer.run
    a.Trainer.run = execute
    try:
        main(sys.argv[1:])
        a.torch.musa.synchronize()
    finally:
        a.Trainer.run = previous
        a._flush_all_logs()
    os._exit(0)
