# deepmd-musa-ext

This wheel provides the MUSA device factory for DeePMD pt_expt SPI v1. The
host implements `deepmd.pt_expt.accelerator.register_provider`. On older hosts
without this module the entry point returns without registering anything.
Missing transitive dependencies and registration errors are propagated.
The loader registers the device only. Install optional compiler, graph and
operator providers as separate distributions with their own entry point names.
The runtime never changes an optimizer, precision, training batch or model.

The optional `fast_nano` training engine is registered lazily through the same
host SPI. It remains an explicit opt-in (`training.execution_engine`), accepts
the validated single-frame DPA4C Nano path, and requires its separately
installed MP31 runtime assets. The engine wheel contains Python source only;
it does not bundle MUSA kernels or runtime binaries. Unsupported trainer,
optimizer, batch or runtime combinations fail during provider preflight.

## Stage 2 frame pool prototype

`deepmd_musa_ext.nano.frame_store.FrameStore` keeps fixed-size frame fields and
offline CSR on the selected device. `assemble(frame_ids)` concatenates frame
rows and rebases local columns, materializes the source atom per edge, and pads
only E-axis arrays to a multiple of 1,024. The valid mask excludes padding;
`n_node` remains one real node count per frame. `auto1024_batch_size(108)` gives
10 frames and `auto1024_batch_size(72)` gives 15 frames, both 1,080 atoms.

`deepmd_musa_ext.nano.csr_core` defines the required model entry point
`forward_csr_batch(batch)`. Its reference pair potential consumes the
concatenated CSR directly, computes energy and analytic force in one tensor
graph, and supports differentiating force loss through that force expression.
Unsupported models can use `execute_frame_batch(..., native_fallback=...)`;
only an explicit `CSRGraphUnsupported` selects fallback, while other errors
propagate. `assign_param_gradients` preserves full parameter shapes, including
all 119 rows of `T`, and stages standard `param.grad` tensors for the native
optimizer without changing optimizer ownership.

The reference potential and CPU tests verify CSR math, edge masking,
double-backward behavior and the 119-row gradient handoff. They are not a DPA
descriptor or a compiled MUSA kernel. The existing Nano trainer still requires
an external DPA model adapter to route its descriptor and native loss through
`forward_csr_batch`; production integration and HybridMuon update equivalence
remain unverified. `benchmarks/stage2_auto1024.py` compares that adapter's CSR
and native forward/backward paths on the same S5000 process, checks outputs and
full `T.param.grad`, and reports the separate external 7,900 atoms/s E baseline.
Its 5x gate is not considered passed until that hardware run completes.

## Use and validation

Build with `python -m pip wheel . --no-deps -w dist`. Install the wheel in a
version-compatible PyTorch and torch_musa environment. The host must request
`DP_DEVICE_PROVIDER=musa` explicitly (leave `DEVICE` unset or set it to `musa`). The plugin imports the accelerator runtime only when
a device service is called. It checks the PrivateUse1 device mapping and
validates LOCAL_RANK before binding.

Run `python -B -m unittest discover -v -s tests` from the source checkout.
For the hardware test, first run `python tests/probe_musa.py --absent` in an
environment without the wheel. Then install the wheel in an isolated copy or
unzip it into an empty directory placed first on PYTHONPATH and run
`python tests/probe_musa.py`. The probe loads the actual wheel entry point
against a recording registry, then runs the real device service. It does not
claim to initialize a full DeePMD model. The recording registry does not
replace the real integration test in the host repository.

## MUSA AOTI export

`dpa-musa-freeze CHECKPOINT OUTPUT` invokes the native `dp --pt-expt freeze`
route after initializing the MUSA runtime. It loads the validated scratch and
BMM compatibility adapters by their Python module names, checks their
digests, and requires a clean export process with the validated torch 2.9.0 /
Triton 3.6.0 ABI. Make the image-provided adapter modules importable on
`PYTHONPATH`; the wheel does not contain those modules or vendor binaries.
The adapters are export-process-only and must not be loaded by inference.

## Shared memory budget

Host code can use `svc = resolve_provider("device", "musa")` from the
host SPI and call `svc.get_workspace(device, **limits)` without importing a
vendor module. Use `with svc.stream(svc.new_stream(device)):` for auxiliary
work and record events before returning ownership to the main stream.

Use `get_workspace(device, budget_bytes=..., reserve_bytes=...)` once per
process and rank before the first consumer. Later consumers use
`get_workspace(device)` and cannot silently replace these settings.
The default cap is one eighth of the device total with 1 GiB driver-free
headroom. Lower free memory triggers eviction of idle scratch and refusal of
new allocations. Resume uses up to 64 MiB of hysteresis. A missing or
unsupported memory query disables new allocations. Device faults propagate.

For scratch, enter the device and stream contexts, then use
`with pool.acquire(("g6", m, n, splits), size_in_bytes) as scratch:`.
None means to take the native path before launch. Live tensors must stay
within the borrow scope on that stream. The pool owns backing storage and
reuses it only on the allocation stream. It never replays a failed operation.
Do not retain these buffers inside a captured graph. For graph-owned storage
or an external cache, use `reserve(("graph", signature), nbytes)` before
allocation and `release(key)` after all users and in-flight events are done.
The owning component must account for its own pinned and captured allocations.
`clear()` evicts idle scratch and does not release external reservations.
The manager reports byte counts, active loans, reuse and evictions via
`stats()`. This is per-process accounting, not coordination across processes.

## S5000 measurement

[Raw observations](evidence/s5000-runtime.json) cover PyTorch 2.9 on a single
MTT S5000. The registration test and the factory call before device resolution
loaded no torch, torch_musa or Triton modules. Invalid ranks and budget
overflow were rejected. Two device streams used distinct buffers, and both
returned the expected values. All seven CPU unit tests also passed.

The synchronized scratch microbenchmark compared A, a fresh 2 MiB tensor
plus fill on the native allocator, against B, acquire plus the same fill.
After 24 warm-ups per arm, three ABBA blocks of 512 calls per arm measured
median 11.35 µs for A and 19.22 µs for B. The manager added 7.87 µs per call.
The purpose here is bounded reusable memory and stream isolation. End-to-end
performance must be checked independently by each consumer.
