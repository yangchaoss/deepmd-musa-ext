import os
from pathlib import Path
kit_dir = os.environ.get("DP_KIT_DIR", "/dev/shm/V3-WAVE-B-F/kit")
out_dir = os.environ.get("DP_SEZM_OUT_DIR", "/dev/shm/V3-WAVE-B-F/run/sezm_proto")
src = Path(f"{kit_dir}/source/op/pt/dpa4/grid_pair.cu").read_text()
s = src[src.index('constexpr int kWarp = 32;') : src.index('\n/// Channels one warp covers.')]
s = s.replace('__global__ __launch_bounds__(kThreads) void', '__device__ __forceinline__ void')
shim = '''struct _musa_dim3 { int x, y, z; };
#define threadIdx (_musa_dim3{TID_X, TID_Y, 0})
#define blockIdx (_musa_dim3{BID_X, BID_Y, 0})
#define blockDim (_musa_dim3{BDIM_X, BDIM_Y, 1})
static __device__ __forceinline__ int min(int a, int b) { return a < b ? a : b; }
static __device__ __forceinline__ float __shfl_xor_sync(unsigned mask, float v, unsigned step) { (void)mask; union { float f; int i; } u, o; u.f = v; o.i = __musa_shfl_xor_sync_i32(u.i, step, 32); return o.f; }
'''
wrappers = []
for p in [9,12,27,48,75,108,147]:
    wrappers += [f'''extern "C" __global__ void grid_pair_fwd_p{p}(const float* left, const float* right, const float* to_grid, const float* from_grid, float* out, int n_node, int c_wide, int n_grid) {{ grid_pair_fwd_kernel<{p}>(left, right, to_grid, from_grid, out, n_node, c_wide, n_grid); }}''',
                 f'''extern "C" __global__ void grid_pair_bwd_p{p}(const float* grad_out, const float* left, const float* right, const float* to_grid, const float* from_grid, float* g_left, float* g_right, int n_node, int c_wide, int n_grid) {{ grid_pair_bwd_kernel<{p}>(grad_out, left, right, to_grid, from_grid, g_left, g_right, n_node, c_wide, n_grid); }}''']
Path(f'{out_dir}/sezm_grid_pair.mu').write_text(shim + '\n' + s + '\n' + '\n'.join(wrappers) + '\n')
