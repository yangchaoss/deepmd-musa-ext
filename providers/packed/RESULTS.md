# Evaluation boundaries and ablation

The paired results below were measured on one S5000 with an A01 DPA4C Nano
FP32 checkpoint after step 512. Both arms used the same eager host stack,
dense NumPy neighbor construction, 119 parameter rows including padding,
and the same image compatibility helpers. The packaged provider module
matches the measured Python source byte for byte. The model and data are
not distributed.

Two fresh workers each compared native evaluation with both policies.
The second worker reversed the policy order. A window alternated eight
72-atom and eight 108-atom frames. Each policy had four warmed windows and
four native windows, two on either side. Each arm contributed 11,520 atoms
over both workers. Host preprocessing, neighbor building, both CSR layouts,
transfers and all five NumPy outputs are timed. Model loading and common
initialization are excluded. Rates divide total atoms by total elapsed time
and retain slow windows.

| Policy | Native atoms/s | Replay atoms/s | Each worker | Pooled | First 112 frames in seconds, native → replay |
|---|---:|---:|---|---:|---|
| Fine, three graphs | 1,367 | 5,672 | 4.10× / 4.20× | 4.15× | 7.19 → 16.20 and 6.86 → 16.03 |
| Merged, two graphs | 1,411 | 4,645 | 4.15× / 2.68× | 3.29× | 7.19 → 11.22 and 6.86 → 10.93 |

The fine capacities were 2048, 4096, 6144, 8192, 10240, 12288 and 16384.
Merged capacities were 6144, 10240 and 16384. Each policy served all
192 calls per worker, including 16 calls without atomic outputs.
The median 16-frame replay windows were 254 and 256 ms. One long merged
window affects the aggregate ranking. Select a policy against the actual
size distribution and expected reuse.

A separate packaged-wheel comparison used two workers and four consecutive
passes over 112 frames per worker, rotating the starting frame. Including
first capture, pooled native, merged and fine elapsed times were 53.09,
23.55 and 28.31 seconds for 77,760 atoms per arm. Merged replay delivered
2.25× the native throughput in this repeated case. Initial capture cost varied between
experiments. A single pass can be slower.

## Numerical checks

For the paired 112-frame comparison (9,720 atoms), both policies and native
evaluation gave about 22.5701 meV/atom energy RMSE and 0.208169 eV/Å force
RMSE against labels. Maximum absolute differences from the matched native
output in those runs are below. The implementation check uses a diagnostic
bound of 0.001 in each column's units. It is independent of label accuracy.

| Policy | Energy (eV) | Force (eV/Å) | Virial (eV) | Atomic energy (eV) | Atomic virial (eV) |
|---|---:|---:|---:|---:|---:|
| Fine | 2.67e-5 | 2.67e-5 | 2.14e-4 | 5.73e-6 | 1.91e-5 |
| Merged | 2.63e-5 | 2.29e-5 | 1.84e-4 | 4.77e-6 | 1.34e-5 |

The separate four-pass run reached a maximum virial difference of
2.75e-4 eV across policies. Repeated frames demonstrate reuse, with no
claim of generalization, training gains or long-run molecular dynamics
stability.

## Packaged regression

A separate eight-frame A01 smoke test used four frames of each size, the
merged capacities and admission on the second use. The installed provider
captured two graphs, served 39 calls and declined two initial calls. After
reloading weights the host bypassed the provider once. A separate one-edge
capacity forced native fallback. The first candidate pass had maximum
absolute differences of 8.59e-6 eV for energy, 4.77e-6 eV/Å for force and
3.06e-5 eV for virial. The check also compared held outputs after further
replay and verified zero outstanding reservations after exit. A diagnostic
device graph with two buckets checked 80 tensors over eight replays. These
smoke checks are excluded from the throughput figures.
