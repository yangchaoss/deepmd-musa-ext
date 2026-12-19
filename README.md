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

`deepmd_musa_ext.nano.deepmd_csr_adapter.DPA4CTrainingAdapter` connects the
FrameStore batch to the actual pt_expt model's `forward_common_lower_graph`
and its native `EnergyLoss`. The comparison path uses the same model's
`forward_ragged`; CSR edge order is `[neighbor, center]`, only E-axis padding
is masked, both destination/source CSR views are prebuilt, and per-frame
`n_node` values are unchanged. `from_config` uses DeePMD's compiled graph
training lower by default (`compile_graph: true`); the same lower carries the
force-loss double backward and uses the prebuilt CSR tensors. Set
`compile_graph: false` only for an explicit eager diagnostic. A host without
the required graph API or graph compile helper fails closed.

On MUSA, the first compiled lower installs a narrow Inductor `extern_kernels.bmm`
shim that repairs zero strides on singleton axes with a no-copy metadata view
and materializes true expanded broadcasts. Keep the adapter alive through
`loss.backward()` and call `adapter.close()` after the final backward to restore
the process-global hook.

The adapter requires all 17 trainable parameters, maps the complete `(119, 8)`
table to `T`, and checks that the native `HybridMuonOptimizer` owns those same
17 parameter objects. It passes `adam_patterns` only when the installed
constructor exposes that option; otherwise it uses the optimizer's native
parameter-name routing. The benchmark compares all 17 `param.grad` tensors,
requires maximum absolute error below `1e-5`, and probes a real HybridMuon step
before timing forward/backward/update. It reports both the R1-E Adam reference
(7,900 atoms/s) and HybridMuon reference (12,611 atoms/s). The separate
reference pair potential remains a CPU contract fixture, not a DPA descriptor.
A diagnostic-only run may set `optimizer` to `null` and pass
`--allow-missing-hybrid-muon`; it records the optimizer gate as unavailable and
cannot pass the target gate.

To run on an S5000, first pack 10×108 and 15×72 frames from DeePMD systems,
using the model cutoff:

```sh
python benchmarks/export_stage2_inputs.py --system "$A01_SYSTEM_108" --natoms 108 --frames 10 --cutoff "$DPA4C_RCUT" --output stage2-108.npz
python benchmarks/export_stage2_inputs.py --system "$A01_SYSTEM_72" --natoms 72 --frames 15 --cutoff "$DPA4C_RCUT" --output stage2-72.npz
python benchmarks/stage2_auto1024.py --adapter deepmd_musa_ext.nano.deepmd_csr_adapter:dpa4c_adapter_factory --adapter-config "$A01_ADAPTER_CONFIG" --input-108 stage2-108.npz --input-72 stage2-72.npz --output stage2-auto1024.json
```

The JSON config contains the DeePMD ``model``, native ``loss`` arguments, and
``optimizer`` config; it may carry a model checkpoint separately. Keep the
full periodic-table ``type_map`` when the run requires the 119-row element
table. On DeePMD hosts without ``model_preset``, provide the expanded model
sections from the same released preset. The result
includes same-device native throughput, CSR throughput, both R1-E reference
rates, output/loss deltas, per-parameter 17-gradient precision, and HybridMuon
step/parameter ownership. The 5x target is a hardware gate, not assumed passed
by the CPU fixture. `--edge-bucket-mode exact` disables E padding for targeted
gradient diagnosis while leaving `n_node` and the loss denominator unchanged.
Normal padded buckets stay 1024-aligned; an unaligned explicit capacity is
accepted only when it equals the valid edge count.
For loss-component checks, `--loss-component energy` or `force` selects one
native `EnergyLoss` term; use `--backward-only` to skip the optimizer-step
probe. The default `combined` setting keeps the full training objective.

## Use and validation

Build with `python -m pip wheel . --no-deps -w dist`. Install the wheel in a
version-compatible PyTorch and torch_musa environment. The host must request
`DP_DEVICE_PROVIDER=musa` explicitly (leave `DEVICE` unset or set it to `musa`). The plugin imports the accelerator runtime only when
a device service is called. It checks the PrivateUse1 device mapping and
validates LOCAL_RANK before binding.

Run `python -B -m unittest discover -v -s tests` from the source checkout.
The scratch manager refuses both cached and new loans whenever the active
stream is capturing, and also refuses when the runtime cannot answer the
capture query. Run `python tests/probe_capture_workspace.py` on an idle S5000
to verify hot-cache and cold-allocation refusal inside a real graph capture,
followed by two valid native graph replays.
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
