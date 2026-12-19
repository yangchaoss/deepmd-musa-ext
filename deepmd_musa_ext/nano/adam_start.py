# SPDX-License-Identifier: LGPL-3.0-or-later
"""Experimental one-step native Adam start for an isolated Nano worker."""

import ctypes as C

import numpy as np

if __package__:
    from .assets import load_abi

    abi = load_abi()
else:
    import abi


def batch_at(system, fid):
    """Use the native data system for the exact frame chosen by the GPU plan."""
    if fid < 0 or getattr(system, "mixed_systems", False):
        raise ValueError("expected a fixed-type frame")
    for sid, ds in enumerate(system.data_systems):
        if ds.modifier is not None:
            raise ValueError("modifiers are unsupported")
        for directory in ds.dirs:
            src = ds._load_set(directory)
            n = len(src["coord"])
            if fid >= n:
                fid -= n
                continue
            system.pick_idx = sid
            batch = {
                k: v[fid : fid + 1].copy()
                if isinstance(v, np.ndarray) and v.ndim and v.shape[0] == n
                else v
                for k, v in src.items()
            }
            batch["natoms_vec"] = system.natoms_vec[sid]
            batch["default_mesh"] = system.default_mesh[sid]
            return batch
    raise IndexError("frame outside the uploaded dataset")


def native_step(worker, i):
    trainer = worker.trainer
    key = trainer.model_keys[0]
    system = trainer.training_data_by_task[key]
    old = vars(system).get("get_batch")
    frame = batch_at(system, int(worker.ids[i]))
    calls = []

    def take():
        if calls:
            raise RuntimeError("multiple draws in native step")
        calls.append(True)
        return frame

    system.get_batch = take
    try:
        if getattr(worker, "recipe", None) is not None and worker.recipe.clip:
            if __package__:
                from .recipe import native_clip
            else:
                from recipe import native_clip

            with native_clip(worker):
                result = trainer.train_step(trainer.training_tasks[key], i)
        else:
            result = trainer.train_step(trainer.training_tasks[key], i)
    finally:
        if old is None:
            del system.get_batch
        else:
            system.get_batch = old
    if not calls or np.float32(result.payload["cur_lr_sched"]) != worker.lr32[i]:
        raise RuntimeError("native and scheduled step do not match")
    return result


def native_state(worker, step):
    state = worker.trainer.optimizer.state
    params = worker.params
    if any(int(state[p]["step"].item()) != step for p in params.values()):
        raise ValueError("inconsistent native Adam step")
    arrays = [abi._pack_weights(params, worker.types)]
    for field in ("exp_avg", "exp_avg_sq"):
        values = {key: state[p][field] for key, p in params.items()}
        arrays.append(abi._pack_weights(values, worker.types))
    if not all(np.isfinite(x).all() for x in arrays) or (arrays[2] < 0).any():
        raise ValueError("invalid native state")
    return tuple(arrays)


def start(worker):
    """Consume precisely step 1. No external reference weights or moments."""
    if (
        not worker.handle
        or worker.poisoned
        or worker.pos != 0
        or not worker.scheduled
        or worker.norm != 1
        or worker.n < 2
        or worker.trainer.optimizer.state
    ):
        raise ValueError("requires a fresh scheduled plain Adam worker")
    worker.poisoned = True
    result = native_step(worker, 0)
    state = native_state(worker, 1)
    lib = worker.lib
    h = worker.handle
    setter = lib.dpa4c_engine_set_adam_state
    setter.argtypes = [C.c_void_p, abi._c_f32p, abi._c_f32p]
    setter.restype = C.c_int
    w, m, v = (abi._ptr_f32(x) for x in state)
    if lib.dpa4c_engine_set_weights(h, w) or setter(h, m, v):
        raise RuntimeError("native to fused Adam handoff failed")
    getter = lib.dpa4c_engine_get_adam_state
    getter.argtypes = setter.argtypes
    getter.restype = C.c_int
    read = np.empty((3, abi.N_PARAMS), dtype=np.float32)
    ww, mm, vv = (abi._ptr_f32(x) for x in read)
    if (
        lib.dpa4c_engine_get_weights(h, ww)
        or getter(h, mm, vv)
        or read.tobytes() != np.stack(state).tobytes()
    ):
        raise RuntimeError("Adam state transfer mismatch")
    worker.pos = 1
    worker.poisoned = False
    return result, state


def first_report(worker):
    """Keep the first training and validation display at its original boundary."""
    result, _ = start(worker)
    worker.poisoned = True
    terms = result.payload["more_loss"]
    worker.metrics[:3] = (
        float(terms["rmse_e"].detach()) ** 2,
        float(terms["rmse_f"].detach()) ** 2,
        float(result.payload["loss"].detach()),
    )
    frame = worker.val[1]
    if worker.lib.dpa4c_engine_eval_frames(
        worker.handle,
        1,
        1,
        abi._ptr_i32(frame),
        float(worker.pe[0]),
        float(worker.pf[0]),
        worker.norm,
        abi._ptr_f64(worker.valid),
    ):
        raise RuntimeError("first validation failed")
    worker.poisoned = False


def sync_optimizer(worker, state):
    """Do not serialize step-one moments together with later model weights."""
    if worker.pos != state["step"] or worker.plan != state["plan"]:
        raise ValueError("inconsistent snapshot")
    optimizer = worker.trainer.optimizer
    for field in ("exp_avg", "exp_avg_sq"):
        slots = {name: optimizer.state[p][field] for name, p in worker.params.items()}
        abi._unpack_weights_to_model(state[field], slots, worker.types)
    for p in worker.params.values():
        optimizer.state[p]["step"].fill_(worker.pos)
    optimizer.param_groups[0]["lr"] = float(
        worker.trainer.lr_schedule.value(worker.pos)
    )
    observed = native_state(worker, worker.pos)
    for index, key in enumerate(("weights", "exp_avg", "exp_avg_sq")):
        if observed[index].tobytes() != state[key].tobytes():
            raise RuntimeError("stale optimizer or model snapshot")
