# Optional graph replay for repeated full validation

Use a single-process eager, uncompressed DPA4C energy model with dense geometry and float32 graph edges. This add-on is scoped to full validation. It does not capture training, loss, optimizer steps or best-model writes.

## Installation and selection

Use the split 0.1.0.dev1 base runtime wheels (musa-torch-ops and deepmd-musa-ext, including the T10 deepmd_musa_replay engine), the matching image FP64 adapter, and the portable validation_frames hook. Install this provider from its own directory with `python -m pip install --no-deps .`. The wheel contributes only deepmd_musa_ext.validation. Install into the same environment as the base namespace. Without those bases this add-on is not a standalone distribution.

```python
from deepmd.pt_expt.train.validation_frames import validation_frames
from deepmd_musa_ext.validation import ValidationReplay
from deepmd_musa_replay.compat import enable_image_fp64

enable_image_fp64()  # in the compatible, dedicated validation process
v = trainer.full_validator
provider = ValidationReplay(next(v.model.parameters()).device)
with validation_frames(v, provider, budget=128 << 20) as plan:
    trainer.run()
print(plan.count, provider.engine.count)
```

Use a private validator and a dedicated process. The host preserves the real batches and the current model. Only the edge axis is padded to a multiple of 8192, up to 1,048,576 edges. Separate graph slots keep the function, stream, types and shapes distinct. Six slots reserve up to 512 MiB each against a 6 GiB workspace budget. Geometry storage has a separate limit. These are reservation limits, not measured memory use. In-place updates remain visible. Storage replacement or a stream change invalidates the binding's cache. Unsupported work may decline before execution. A submission error propagates.

## Four-arm reproduction

Run the native FullValidator first. Use fresh validator instances with identical data, weights, ordering and auto-batching. Leave the native arm unbound. For geometry alone bind validation_frames without a provider. For graph alone bind with a new ValidationReplay and zero geometry budget. For both use a separate provider and a 128 MiB geometry budget. Call FullValidator.run on each of five successive weight snapshots, exchanging the order after each snapshot. Repeat in another process with the opposite initial order. Synchronize at both ends. Exclude model loading, parameter copying, reference comparisons and best-checkpoint writes. Record the first call separately. Compare the same batch outputs and all label metrics. Check replay and build counts to exclude unintended fallback. Repeat in two fresh processes over 40 validations including capture for the break-even check.

The supplied measurements cover a single S5000, single-process A01 Nano, 112 frames and 9720 atoms per pass, split into 11 batches. Reuse these measurements only for that scope. Infrequent validation can be slower. The graph-only arm was 2.25× warm and 0.22× including the first call over five passes. Adding replay to cached geometry increased warm throughput from 17,522 to 134,372 atoms/s. Combined versus native was 8.58× warm but only 1.18× over forty calls.

Run `python -m pytest -q tests` from this directory for CPU boundary tests with a recording engine and an independent calculation from the measured timings in the fixture. They do not substitute for device execution.
