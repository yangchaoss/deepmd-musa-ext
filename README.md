# deepmd-musa-ext

> 中文多仓库快速上手与最终结果总览请见 [USAGE_ZH.md](USAGE_ZH.md)。

Opt-in MUSA middleware for the DeePMD-kit `pt_expt` (PyTorch Export) route:
a `fast_nano` training-engine SPI provider, a rank-local MUSA device/workspace
provider, and a portable AOTI freeze front end. The wheel is Python source only;
it bundles no MUSA binaries and never changes an optimizer, precision, training
batch, loss or model on its own.

## 1. Environment

| Item | Value |
|---|---|
| GPU | MTT S5000 (single card per rank) |
| Platform | MUSA; `torch_musa`; PyTorch 2.9.0 |
| Host | DeePMD-kit `pt_expt` (integrated and measured at upstream `08585ee2`) |
| CLI | `dp --pt-expt train` / `dp --pt-expt freeze` / `dp --pt-expt test` |
| Python | >= 3.10 |
| Runtime deps | `numpy>=1.23` only |

The Python package imports on a CPU-only host: no torch, torch_musa or triton
module is imported at package or entry-point import time.

## 2. Optimization principle

The host CLI owns training, but delegates the per-step training math and the
device services through the `deepmd.pt_expt.accelerator` SPI v1. `deepmd-musa-ext`
registers into that SPI and routes the validated DPA4C-Nano `auto:1024` step
through a multi-frame fused C++ core, folds the HybridMuon Muon stage into a
single Route-3 MUSA launch, and bounds MUSA memory with an explicit workspace guard.
Everything else is refused or falls back to the untouched native path.

```
  dp --pt-expt train | freeze | test
                │
                ▼
  deepmd.pt_expt.accelerator  ── SPI v1 ─────────────────────────────┐
    register_engine(...)        group "deepmd.pt_expt.training_engine"│
    register_provider("device") group "deepmd.pt_expt"                │
                │                                                    │
                ▼                                                    │
  deepmd_musa_ext.bootstrap                                          │
    fast_nano_factory  ──► deepmd_musa_ext.nano.spi_engine            │
                            FastNanoEngine                            │
                               │  admit / refuse (fail-closed gate)  │
                               ▼                                     │
    Multi-frame fused C++ core                                       │
      native/dpa4c_train_engine.cpp + native/dpa4c_train_kernels.mu  │
      (auto:1024 frame pool: nano/frame_store.py,                    │
       nano/deepmd_csr_adapter.py)                                   │
                               │                                     │
                               ├─► Route-3 C++ HybridMuon NS5 orthogonalizer
                               │     (nano/native_hybridmuon_ns5.py)
                               │                                     │
    device provider  ──► deepmd_musa_ext.device (MusaDevice)         │
      + MUSA workspace guard: deepmd_musa_ext.runtime.workspace       │
                               │                                     │
    dpa-musa-freeze ──► deepmd_musa_ext.export.aoti (AOTI freeze) ◄───┘
```

## 3. Optimization content

1. **SPI v1 fail-closed training engine.** `FastNanoEngine` (`nano/spi_engine.py`)
   implements `supports(request)` and `train_step(request)`. `supports` runs a
   pure-Python admission gate and never raises: a non-Nano request is refused
   before any device state changes (`supports_refused`), and each refusal reason
   is counted in the engine receipt.
2. **`auto:1024` frame pool.** `nano/frame_store.py` holds fixed-size frame
   fields with offline CSR; `nano/deepmd_csr_adapter.py` binds the pool to the
   real `forward_common_lower_graph` and native `EnergyLoss`. `assemble()` pads
   only E-axis arrays to a 1,024 multiple; `n_node` stays one real node count
   per frame, and the valid mask excludes padding.
3. **Folded HybridMuon.** `nano/native_hybridmuon_ns5.py` folds the Muon stage
   (Nesterov momentum, Magma damping, weight decay and the Gram / Newton-Schulz
   update) of a validated HybridMuon step into one Route-3 `apply_step` launch; the
   Adam stage remains eager. Out-of-range matrices, non-single-block batches,
   per-parameter Adam clocks or a non-default `lr_adjust` fall back to the
   untouched eager implementation with the orthogonalizer hook still installed.
4. **Host-overhead de-duplication.** Per-step static work is computed once and
   reused while the signature is unchanged: `_check` (request validation),
   `build_bundle`/`_build_bundle` (fused argument bundles), `_buffers` (descriptor
   `mean`/`stddev`/`out_bias`) and `_type_count` (per-type bias table).
5. **MUSA runtime + graph-capture workspace guard.** `device.py` exposes
   `bind_device`, memory/stream/event services and the process-local
   `WorkspaceManager` (`runtime/workspace.py`). The manager refuses both cached
   and new scratch loans while the active stream is capturing the graph, and also
   refuses when the runtime cannot report the capture state.
6. **Portable AOTI freeze.** `export/aoti.py` provides `dpa-musa-freeze`, which
   loads validated MUSA scratch/BMM export adapters by module name, checks their
   sha256 digests against the importable modules before execution, and then runs
   the native `dp --pt-expt freeze` route.

## 4. Install and CLI usage

Build the wheel from the source checkout:

```sh
python -m pip wheel . --no-deps -w dist
```

Install the wheel into a version-compatible PyTorch + torch_musa environment
(the wheel declares only `numpy>=1.23`; torch/torch_musa come from the image):

```sh
python -m pip install --no-deps dist/deepmd_musa_ext-0.1.0-py3-none-any.whl
```

Entry points installed by the wheel:

| Group | Name | Target |
|---|---|---|
| `deepmd.pt_expt` | `musa` | `deepmd_musa_ext.bootstrap` |
| `deepmd.pt_expt.training_engine` | `fast_nano` | `deepmd_musa_ext.bootstrap:fast_nano_factory` |
| `project.scripts` | `dpa-musa-freeze` | `deepmd_musa_ext.export.aoti:main` |

Device selection is explicit; the host must request the MUSA provider:

```sh
DP_DEVICE_PROVIDER=musa dp --pt-expt train <input.json>
DP_DEVICE_PROVIDER=musa dp --pt-expt test <model.pt2> -s <system> -n 112
dpa-musa-freeze CHECKPOINT OUTPUT
```

Selecting the engine is likewise explicit (`training.execution_engine =
"fast_nano"`). On a host whose SPI predates one of the two APIs the module still
imports and registers only the API that is present.

### 4.1 One-shot install of the coordinated stack

The middleware is strictly **three routes = three repositories**. Acceleration
needs all three trunks present at once: the `deepmd-kit` host that owns the CLI
and the SPI (route 1), this package with the device provider + `fast_nano` engine
+ AOTI freeze (route 2), and `dpa-accel-replay`, the MUSA low-level runtime and
operator route (route 3: `compile2`, `eval_graph_replay`, Route-3 HybridMuon NS5
kernels, and the `musa_ops` V22 dense neighbours + deterministic CSR operators).
`dpa-accel-csr` was folded into route 3 and archived, so it is no longer a
separate install input. `scripts/install_middleware.sh` clones, installs and
compiles the three repositories in the required order, then prints the
environment and the verification commands:

```sh
scripts/install_middleware.sh --workdir ./dpa-musa-middleware --verify
```

Options: `--workdir`, `--python`, `--venv`, `--prefix`, `--org`, `--github`,
`--branch-kit/-ext/-replay`, `--skip-clone`, `--skip-build` (install the
wheels only and reuse existing `native/` builds) and `--verify` (check the entry
points and native artifacts, then run the pure-CPU unit tests). Defaults:
`--org yangchaoss`, `deepmd-kit@master` and the other two `@main`; the two
`native/` trees are compiled into `build/fused` (`libdpa4c_train.so` +
`dpa4c_train_kernels.mubin`) and `build/hybridmuon` (`hybridmuon_ns5.mubin` +
`libmusa_driver_bridge.so`). Only Python sources are installed into the
environment; the native trees are built separately with the MUSA toolchain and
are bundled into no wheel. See [`USAGE_ZH.md`](USAGE_ZH.md) for the Chinese
three-route mapping.

### 4.2 One engine for the whole DPA family, and why no variable is needed

Installing the wheel is enough to switch a machine on. Importing `deepmd`
loads this package, which looks for a MUSA device, binds it when one is present,
and registers two training engines:

- `musa_general` — the unified entry point for the whole DPA4/DPA4C family
  (`Nano`, `Mini`, `Air`, `Plus`). Each training step is classified before any
  device state changes: a layout matching the tuned `DPA4C-Nano` case is passed
  silently to the fused multi-frame routine, and every other DPA request goes
  through the general MUSA path. A request that cannot be served is refused
  with a stated reason instead of producing a wrong number.
- `fast_nano` — kept unchanged so existing `v1.0.0-nano` configurations keep
  working. New runs can use `musa_general` for all model sizes.

Nothing has to be exported. `DP_DEVICE_PROVIDER` is still readable as an
optional override: `musa` insists on the MUSA runtime and stops with an error
if it is absent, while `off` (also `cpu`, `cuda`, `none`) skips the automatic
bind. Without the variable, a host without MUSA simply stays on its normal
device. Details and the Chinese guide: [`USAGE_ZH.md`](USAGE_ZH.md).

## 5. Measured benchmark and accuracy

Measured on a single MTT S5000 (80 GB) directly
from the merged trunks with no compatibility shim: `deepmd-kit@master`
`9977afefc29ebb4608653c8009285c02d864bb8e`, `deepmd-musa-ext@main`
`96840e485cf09a0d27d9b9138c0209edc4df4edf`, `dpa-accel-replay@main`
`51a88ba7dbb79f011831ab3380840cda1181a002`. The `v1.0.0-nano` three-repo tags
reproduce this recipe end to end (see the release notes).

DPA4C-Nano standard benchmark dataset (`A01`, mean 1,080 atoms/step), `batch_size="auto:1024"` + `HybridMuon`, `policy=required`,
`engine=fast_nano`, trained from scratch over a full 2,000 real
`dp --pt-expt train` steps:

| Platform / route | Engine | Launch-to-checkpoint | Steps 801–2000 steady | vs S5000 native | vs H20 native |
|---|---|---:|---:|---:|---:|
| S5000 native baseline | `off` | ~170 s | 12,611 atoms/s | 1.00× | 0.35× |
| H20 native baseline | native `pt_expt` | 75.7 s | 35,711 atoms/s | 2.83× | 1.00× |
| **S5000 `fast_nano` (`main`)** | `fast_nano` | **58.59 s** | **75,553 atoms/s** | **5.99×** | **2.12×** |

Engine receipt: `steps=2000`, `atoms=2,160,000`, `supports_checked=2000`,
`supports_refused=0`, `folded_steps=2000`, `folded_fallbacks=0`,
`native_fallback_shapes=[]`; resolved engine `FastNanoEngine`, no
`resolved=native` and no fallback.

`dp --pt-expt freeze` exports a portable graph `.pt2` (`lower_kind=graph`, sha256
`faab280e6c3818bbe59a29ea46bd2e01784dfc8ac6f17805063a6457f04639b8`). An
independent process then runs the 112-frame `dp --pt-expt test` twice on that
frozen model — native lower and `DP_PT_EXPT_EVAL_GRAPH_REPLAY=required`:

| Route | Energy RMSE / Natoms | Force RMSE |
|---|---:|---:|
| Native lower | 2.249909e-01 eV | 1.663459e+00 eV/Å |
| Graph replay (`required`) | 2.249909e-01 eV | 1.663459e+00 eV/Å |
| Delta | 0.00 % | 0.00 % |

Both routes agree exactly, so the portable freeze reproduces the native
evaluation; the absolute RMSE is that of the from-scratch 2,000-step trunk
model. Folded-vs-eager single-step HybridMuon maximum relative difference stays
at **9.07e-08**.

## 6. Applicable boundary and fail-closed behaviour

Accepted model/route (nothing outside this set is accelerated):

- DPA4C-Nano architecture: `channels=8`, `lmax=2`, `neuron=96/96/96`,
  17 optimizer tensors;
- optimizer `HybridMuon` (Nesterov momentum + Magma damping + weight decay +
  native Adam parameters);
- `batch_size="auto:1024"`, FP32, MSE loss with energy and force terms, no
  Huber loss, no intensive energy normalization;
- HybridMuon matrices `min(rows, cols) <= 96` and `max(rows, cols) <= 128`.

Fail-closed contract:

- a non-Nano request is refused before any device state change; with policy
  `required` the engine raises (`RuntimeError`) and no checkpoint is written;
- with policy `auto` the host falls back to the byte-exact native path
  (3-step weights vs pure `off`: `max_abs_diff = 0.0` over 174 tensors);
- out-of-range matrix shapes or any other non-matching Muon configuration fall
  back to the untouched eager optimizer step;
- capture-time workspace scratch loans are refused (hot cache hits and cold
  allocations alike), and also when the runtime cannot report the capture state;
- the wheel bundles no MUSA binaries: `native/` carries only source
  (`.cpp`, `.mu`, `.h`, `.py`, `.sh`); runtimes and `.mubin` builds stay outside
  the distribution.

## 7. Unit tests

Tests are pure CPU and need no MUSA device; a system python with torch CPU is
enough.

```sh
PYTHONPATH="$PWD" python3 -m pytest -q tests
```

Coverage: SPI v1 registration (engine and the optional guarded device provider),
the `FastNanoEngine` admission accept and fail-closed refusal paths, folded
HybridMuon numeric equivalence against an independently written CPU reference,
the MUSA device/workspace guard (including capture-time refusal), the CSR
adapter/frame-pool contracts, and the AOTI freeze adapter digests.

Hardware probes (run on an S5000 when available):

```sh
python3 tests/probe_musa.py
python3 tests/probe_capture_workspace.py
```

`probe_musa.py --absent` first checks the no-wheel case, then re-runs the real
wheel entry point against a recording registry and the real device service.
`probe_capture_workspace.py` verifies hot-cache and cold-allocation refusal
inside a real graph capture, followed by two valid native graph replays on an
idle card.
