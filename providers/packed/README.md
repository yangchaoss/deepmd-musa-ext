# Packed CSR replay for repeated DeepPot evaluation

Use this optional provider with a frozen DPA4C checkpoint in an exclusive MUSA
worker. It implements the ten-tensor `checkpoint_context` contract. The host
continues to wrap coordinates, build neighbors and both CSR layouts, transfer
the frame, and restore NumPy outputs. The provider packs the existing orders
and row pointers, pads only the edge dimension, then delegates to the T10
graph engine. Every call refreshes geometry and metadata. Returned tensors
belong to the caller.

## Install in an isolated worker

The tested host uses DeePMD-kit `9314b9f85` with the FP32 graph-edge fix,
the MUSA device registration hook and the eager checkpoint provider hook. The
reference environment used the complete portable patch series with the other
options off. The provider does not load an inference engine by itself.

The pinned runtime pair is `musa-torch-ops==0.1.0.dev1` (workspace, device,
FP64 adapter) and `deepmd-musa-ext==0.1.0.dev1` (T10
`deepmd_musa_replay.engine.ShapeBucketGraphEngine`). Install both wheels into
the **same** environment. The provider wheel installs only
`deepmd_musa_ext.packed`. A separate model-level router is unnecessary.
The hardware checks use Python 3.10, torch 2.9.0, torch_musa, the validated
image's `musa_compat` and its capture-safe FP64 adapter. Select the low
interface before importing DeePMD.

Run from this directory with the corresponding wheels in `$WHEELS`.

```sh
python -m pip install --no-index --no-deps "$WHEELS"/musa_torch_ops-0.1.0.dev1-*.whl "$WHEELS"/deepmd_musa_ext-0.1.0.dev1-*.whl
python -m pip install --no-index --no-deps --no-build-isolation .
export DP_DEVICE_PROVIDER=musa DP_INTERFACE_PREC=low TEST_MUSA_GEOMETRY=1
export TORCH_USE_MUSA_DOUBLE_CAST=0 TORCH_ALLOW_TF32_MUBLAS_OVERRIDE=0
python -m pytest -q tests
python tests/check_graph.py
python tests/check_deeppot.py "$CHECKPOINT" "$SYSTEM_A" "$SYSTEM_B" --limit 4
```

The real-input test expects periodic DeepMD systems with `type.raw`,
`type_map.raw`, and coordinate and box arrays under `set.*`. It enables
only the image helpers used by the measured NumPy path, checks overflow,
deferred admission, weight invalidation, held outputs and pool cleanup, and
compares five atomic and three default outputs. Use a disposable model in
this check because it reloads the state dictionary. See [the measured
ablation](RESULTS.md) for the separate timing protocol.

## Bind explicitly

After loading the image helpers as in `tests/check_deeppot.py`, set up a
single worker as follows.

```python
from deepmd.infer import DeepPot
from deepmd.pt_expt.infer.checkpoint_context import checkpoint_context
from deepmd_musa_ext.packed import PackedReplay
from deepmd_musa_replay.compat import enable_image_fp64

dp = DeepPot(checkpoint, neighbor_graph_method="dense", auto_batch_size=False)
model = dp.deep_eval._dpmodel.eval().requires_grad_(False)
enable_image_fp64()
device = model.atomic_model.descriptor.stddev.device
provider = PackedReplay(device, buckets=(6144, 10240, 16384), min_uses=2)
with checkpoint_context(dp, provider) as stats:
    for coords, cell, types in frames:
        outputs = dp.eval(coords, cell, types, atomic=True)
```

The default `min_uses=1` admits the first eligible call. Higher values defer
capture by atom-count and edge-capacity pair. Each stream and tensor
signature gets its own slot within a four-slot LRU. The shared workspace
budget is 768 MiB with a reservation of 128 MiB per graph. These are
reservation limits. Measure actual memory separately.

Use native evaluation for short jobs. Missing runtime support, an empty
graph, oversized inputs or incompatible metadata decline before replay.
The default atom limit is 640, the largest default capacity is 16,384
edges, and the measured performance covers only 72 and 108 atoms.
The host checks model identity and weight versions. Do not mutate model
configuration or storage in place, switch threads or share one provider
across live contexts. Errors after submission propagate to the caller.
This path does not support training, PT2 or batched inference.
