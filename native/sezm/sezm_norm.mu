struct _musa_dim3 { int x, y, z; };
#define threadIdx (_musa_dim3{TID_X, TID_Y, 0})
#define blockIdx  (_musa_dim3{BID_X, BID_Y, 0})
#define blockDim  (_musa_dim3{BDIM_X, BDIM_Y, 1})
#define gridDim   (_musa_dim3{GDIM_X, 1, 1})

static __device__ __forceinline__ float atomicAdd(float* addr, float val) { return atomicAdd_g(addr, val); }
static __device__ __forceinline__ float __shfl_down_sync(unsigned mask, float v, unsigned delta) {
    (void)mask;
    union { float f; int i; } u, o;
    u.f = v;
    o.i = __musa_shfl_down_sync_i32(u.i, delta, 32);
    return o.f;
}

static __device__ __forceinline__ float block_reduce_sum(float val, float* smem) {
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffffu, val, (unsigned)offset);
    }
    if (lane == 0) {
        smem[warp] = val;
    }
    __syncthreads();
    if (warp == 0) {
        float v = (tid < (blockDim.x >> 5)) ? smem[tid] : 0.0f;
        for (int offset = 16; offset > 0; offset >>= 1) {
            v += __shfl_down_sync(0xffffffffu, v, (unsigned)offset);
        }
        if (tid == 0) {
            smem[0] = v;
        }
    }
    __syncthreads();
    return smem[0];
}

extern "C" __global__ void equiv_rmsnorm_fwd_f32(
    const float* __restrict__ x,
    const float* __restrict__ scale,
    const float* __restrict__ bias,
    float* __restrict__ y,
    float* __restrict__ inv_rms_out,
    float* __restrict__ mean0_out,
    long N, int F, int C, int lmax, float eps)
{
    __shared__ float smem[32];
    const long idx = (long)blockIdx.x;
    if (idx >= N * (long)F) return;
    const long n = idx / (long)F;
    const int f = (int)(idx % (long)F);
    const int tid = threadIdx.x;
    const int D = (lmax + 1) * (lmax + 1);
    const long x_base = n * (long)D * (long)F * (long)C + (long)f * (long)C;
    const long d_stride = (long)F * (long)C;

    // 1. Mean of scalar slice d=0
    float sum0 = 0.0f;
    for (int c = tid; c < C; c += blockDim.x) {
        sum0 += x[x_base + (long)c];
    }
    const float mean0 = block_reduce_sum(sum0, smem) / (float)C;
    if (tid == 0) {
        mean0_out[idx] = mean0;
    }

    // 2. Degree-balanced mean variance
    const float base_w = 1.0f / ((float)(lmax + 1) * (float)C);
    float local_mv = 0.0f;
    for (int c = tid; c < C; c += blockDim.x) {
        const float xc0 = x[x_base + (long)c] - mean0;
        local_mv += xc0 * xc0 * base_w;
    }
    for (int l = 1; l <= lmax; ++l) {
        const float w_l = base_w / (float)(2 * l + 1);
        const int d_start = l * l;
        const int d_end = (l + 1) * (l + 1);
        float acc_l = 0.0f;
        for (int d = d_start; d < d_end; ++d) {
            const long off = x_base + (long)d * d_stride;
            for (int c = tid; c < C; c += blockDim.x) {
                const float xv = x[off + (long)c];
                acc_l += xv * xv;
            }
        }
        local_mv += acc_l * w_l;
    }
    const float mv = block_reduce_sum(local_mv, smem);
    const float inv_rms = rsqrtf(mv + eps);
    if (tid == 0) {
        inv_rms_out[idx] = inv_rms;
    }

    // 3. Normalize, scale, and add scalar bias
    const long s_f_off = (long)f * (long)C;
    const long s_l_stride = (long)F * (long)C;
    for (int c = tid; c < C; c += blockDim.x) {
        const float xc0 = x[x_base + (long)c] - mean0;
        y[x_base + (long)c] = xc0 * inv_rms * scale[s_f_off + (long)c] + bias[s_f_off + (long)c];
    }
    for (int l = 1; l <= lmax; ++l) {
        const long s_off = (long)l * s_l_stride + s_f_off;
        const int d_start = l * l;
        const int d_end = (l + 1) * (l + 1);
        for (int d = d_start; d < d_end; ++d) {
            const long off = x_base + (long)d * d_stride;
            for (int c = tid; c < C; c += blockDim.x) {
                y[off + (long)c] = x[off + (long)c] * inv_rms * scale[s_off + (long)c];
            }
        }
    }
}

extern "C" __global__ void equiv_rmsnorm_bwd_f32(
    const float* __restrict__ dy,
    const float* __restrict__ x,
    const float* __restrict__ scale,
    const float* __restrict__ inv_rms_in,
    const float* __restrict__ mean0_in,
    float* __restrict__ dx,
    float* __restrict__ dscale,
    float* __restrict__ dbias,
    long N, int F, int C, int lmax)
{
    __shared__ float smem[32];
    const long idx = (long)blockIdx.x;
    if (idx >= N * (long)F) return;
    const long n = idx / (long)F;
    const int f = (int)(idx % (long)F);
    const int tid = threadIdx.x;
    const int D = (lmax + 1) * (lmax + 1);
    const long x_base = n * (long)D * (long)F * (long)C + (long)f * (long)C;
    const long d_stride = (long)F * (long)C;
    const long s_f_off = (long)f * (long)C;
    const long s_l_stride = (long)F * (long)C;

    const float inv_rms = inv_rms_in[idx];
    const float mean0 = mean0_in[idx];

    // Pass 1: accumulate dot(u, xc), u0_sum, dscale, and dbias
    float local_dot = 0.0f;
    float local_u0_sum = 0.0f;
    for (int c = tid; c < C; c += blockDim.x) {
        const float xc0 = x[x_base + (long)c] - mean0;
        const float g0 = dy[x_base + (long)c];
        const float s0 = scale[s_f_off + (long)c];
        const float u0 = g0 * s0;
        local_dot += u0 * xc0;
        local_u0_sum += u0;
        atomicAdd(&dbias[s_f_off + (long)c], g0);
        atomicAdd(&dscale[s_f_off + (long)c], g0 * xc0 * inv_rms);
    }
    for (int l = 1; l <= lmax; ++l) {
        const long s_off = (long)l * s_l_stride + s_f_off;
        const int d_start = l * l;
        const int d_end = (l + 1) * (l + 1);
        for (int c = tid; c < C; c += blockDim.x) {
            const float s_val = scale[s_off + (long)c];
            float ds_acc = 0.0f;
            for (int d = d_start; d < d_end; ++d) {
                const long off = x_base + (long)d * d_stride;
                const float xv = x[off + (long)c];
                const float g = dy[off + (long)c];
                local_dot += (g * s_val) * xv;
                ds_acc += g * xv;
            }
            atomicAdd(&dscale[s_off + (long)c], ds_acc * inv_rms);
        }
    }

    const float dot = block_reduce_sum(local_dot, smem);
    const float u0_sum = block_reduce_sum(local_u0_sum, smem);
    const float coeff = inv_rms * inv_rms * dot;
    const float mean_dx0 = inv_rms * (u0_sum / (float)C);
    const float base_w = 1.0f / ((float)(lmax + 1) * (float)C);

    // Pass 2: compute dx
    for (int c = tid; c < C; c += blockDim.x) {
        const float xc0 = x[x_base + (long)c] - mean0;
        const float u0 = dy[x_base + (long)c] * scale[s_f_off + (long)c];
        dx[x_base + (long)c] = inv_rms * (u0 - coeff * base_w * xc0) - mean_dx0;
    }
    for (int l = 1; l <= lmax; ++l) {
        const float w_l = base_w / (float)(2 * l + 1);
        const long s_off = (long)l * s_l_stride + s_f_off;
        const int d_start = l * l;
        const int d_end = (l + 1) * (l + 1);
        for (int d = d_start; d < d_end; ++d) {
            const long off = x_base + (long)d * d_stride;
            for (int c = tid; c < C; c += blockDim.x) {
                const float xv = x[off + (long)c];
                const float u = dy[off + (long)c] * scale[s_off + (long)c];
                dx[off + (long)c] = inv_rms * (u - coeff * w_l * xv);
            }
        }
    }
}
