import os
from pathlib import Path
kit_dir = os.environ.get("DP_KIT_DIR", "/dev/shm/V3-WAVE-B-F/kit")
out_dir = os.environ.get("DP_SEZM_OUT_DIR", "/dev/shm/V3-WAVE-B-F/run/sezm_proto")
src=Path(f'{kit_dir}/source/op/pt/dpa4/zonal_scatter.cu').read_text()
a=src.index('constexpr int kWarp = 32;')
b=src.index('\nvoid check_inputs',a)
k=src[a:b].replace('__global__ __launch_bounds__(kThreads)', '__device__ __forceinline__').replace('#include <stdint.h>', '')
head='''typedef long int64_t;\ntypedef unsigned long uint64_t;\nstruct _musa_dim3 { int x, y, z; };\n#define threadIdx (_musa_dim3{TID_X, TID_Y, 0})\n#define blockIdx (_musa_dim3{BID_X, BID_Y, 0})\n#define blockDim (_musa_dim3{BDIM_X, BDIM_Y, 1})\nstatic __device__ __forceinline__ float fmaf(float a, float b, float c) { return a * b + c; }
static __device__ __forceinline__ int min(int a, int b) { return a < b ? a : b; }\nstatic __device__ __forceinline__ float __shfl_down_sync(unsigned mask, float v, int d) { (void)mask; union { float f; int i; } u, o; u.f = v; o.i = __musa_shfl_down_sync_i32(u.i, d, 32); return o.f; }\n'''
wrap='\n'
for L in range(1,7):
 wrap+=f'''extern "C" __global__ void zonal_scatter_fwd_l{L}(const float*z,const float*r,const int64_t*o,const int64_t*p,const float*s,float*y,int n,int c,int q){{zonal_scatter_fwd_kernel<{L}>(z,r,o,p,s,y,n,c,q);}}\n'''
 wrap+=f'''extern "C" __global__ void zonal_scatter_bwd_l{L}(const float*g,const float*z,const float*r,const int64_t*d,const float*s,float*gz,float*gr,long e,int c,int q){{zonal_scatter_bwd_kernel<{L}>(g,z,r,d,s,gz,gr,e,c,q);}}\n'''
Path(f'{out_dir}/sezm_zonal_scatter.mu').write_text(head+k+wrap)
