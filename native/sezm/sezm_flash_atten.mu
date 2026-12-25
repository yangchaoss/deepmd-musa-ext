struct _musa_dim3 { int x, y, z; };
#define threadIdx (_musa_dim3{TID_X, TID_Y, 0})
#define blockIdx  (_musa_dim3{BID_X, BID_Y, 0})
#define blockDim  (_musa_dim3{BDIM_X, BDIM_Y, 1})
#define gridDim   (_musa_dim3{GDIM_X, 1, 1})
static __device__ __forceinline__ float __shfl_down_sync(unsigned mask, float v, unsigned delta) {
    (void)mask; union { float f; int i; } u, o; u.f = v; o.i = __musa_shfl_down_sync_i32(u.i, delta, 32); return o.f;
}

static __device__ __forceinline__ float warp_sum(float v) {
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffff, v, off);
    return v;
}

template <bool ONE_WARP>
static __device__ __forceinline__ float reduce_to_c0(float v, float* smem, int& ping) {
    v = warp_sum(v);
    if constexpr (ONE_WARP) {
        return v;
    } else {
        const int lane = threadIdx.x & 31;
        const int warp = threadIdx.x >> 5;
        float* buf = smem + ping * 8;
        if (lane == 0) buf[warp] = v;
        __syncthreads();
        ping ^= 1;
        float tot = 0.0f;
        if (warp == 0) {
            const int n_warps = (blockDim.x + 31) >> 5;
            tot = (lane < n_warps) ? buf[lane] : 0.0f;
            tot = warp_sum(tot);
        }
        return tot;
    }
}

static __device__ __forceinline__ float block_sum(float v, float* smem) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffff, v, off);
    if (lane == 0) smem[warp] = v;
    __syncthreads();
    const int n_warps = (blockDim.x + 31) >> 5;
    float tot = 0.0f;
    if (warp == 0) {
        tot = (lane < n_warps) ? smem[lane] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) tot += __shfl_down_sync(0xffffffff, tot, off);
        if (lane == 0) smem[0] = tot;
    }
    __syncthreads();
    return smem[0];
}

template <int L>
__device__ __forceinline__ void flash_fwd_impl(
    const float* __restrict__ xl,
    const float* __restrict__ runs,
    const float* __restrict__ resc,
    const float* __restrict__ alpha,
    const long* __restrict__ order,
    const long* __restrict__ row_ptr,
    float* __restrict__ out,
    long N, int F, int Cf, int H,
    long xs0, long xs1, long xs2) {
    constexpr int DIM = (L + 1) * (L + 1);
    constexpr int NW = 3 * DIM - 2;
    const long n = blockIdx.x;
    if (n >= N) return;
    const int c = threadIdx.x;
    const int c_wide = F * Cf;
    if (c >= c_wide) return;

    const int f = c / Cf;
    const int cf = c - f * Cf;
    const int hd = Cf / H;
    const int h = cf / hd;

    float acc[DIM];
    #pragma unroll
    for (int d = 0; d < DIM; ++d) acc[d] = 0.0f;

    const long start = row_ptr[n];
    const long end = row_ptr[n + 1];
    for (long i = start; i < end; ++i) {
        const long e = order[i];
        const float a = alpha[(e * F + f) * H + h];
        const float* xb = xl + e * xs0 + (long)f * xs1 + cf;
        const float* rb = runs + e * NW;

        float x0[L + 1];
        float xm[L];
        float xp[L];
        #pragma unroll
        for (int l = 0; l <= L; ++l) x0[l] = xb[l * xs2] * a;
        #pragma unroll
        for (int l = 1; l <= L; ++l) {
            xm[l - 1] = xb[(L + l) * xs2] * a;
            xp[l - 1] = xb[(2 * L + l) * xs2] * a;
        }
        #pragma unroll
        for (int l = 0; l <= L; ++l) {
            const int base = l * l;
            const float xv0 = x0[l];
            #pragma unroll
            for (int j = 0; j < 2 * l + 1; ++j) {
                float v = rb[base + j] * xv0;
                if (l >= 1) {
                    v += rb[DIM + base - 1 + j] * xm[l - 1];
                    v += rb[2 * DIM + base - 2 + j] * xp[l - 1];
                }
                acc[base + j] += v;
            }
        }
    }
    float* ob = out + n * (long)DIM * c_wide + c;
    #pragma unroll
    for (int d = 0; d < DIM; ++d) {
        ob[(long)d * c_wide] = acc[d] * resc[d];
    }
}

template <int L, bool ONE_WARP>
__device__ __forceinline__ void flash_bwd_impl(
    const float* __restrict__ gp,
    const float* __restrict__ xl,
    const float* __restrict__ runs,
    const float* __restrict__ resc,
    const float* __restrict__ alpha,
    const long* __restrict__ dst,
    float* __restrict__ gxl,
    float* __restrict__ gruns,
    float* __restrict__ galpha,
    long E, int F, int Cf, int H,
    long xs0, long xs1, long xs2) {
    constexpr int DIM = (L + 1) * (L + 1);
    constexpr int NW = 3 * DIM - 2;
    const long e = ONE_WARP ? ((long)blockIdx.x * 8 + (threadIdx.x >> 5)) : (long)blockIdx.x;
    if (e >= E) return;
    const int c = ONE_WARP ? (threadIdx.x & 31) : threadIdx.x;
    const int c_wide = F * Cf;
    const bool active = (c < c_wide);
    const int f = active ? (c / Cf) : 0;
    const int cf = active ? (c - f * Cf) : 0;
    const int hd = Cf / H;
    const int h = active ? (cf / hd) : 0;
    const long n = dst[e];

    const float a = active ? alpha[(e * F + f) * H + h] : 0.0f;
    const float* xb = xl + e * xs0 + (long)f * xs1 + (active ? cf : 0);
    const float* rb = runs + e * NW;
    const float* gpb = gp + n * (long)DIM * c_wide + (active ? c : 0);
    float* gxb = gxl + e * xs0 + (long)f * xs1 + (active ? cf : 0);

    __shared__ float smem[ONE_WARP ? 1 : 16];
    __shared__ float s_resc[DIM];
    if (threadIdx.x < DIM) s_resc[threadIdx.x] = resc[threadIdx.x];
    __syncthreads();
    int ping = 0;
    float* grb = gruns + e * NW;
    float ga_acc = 0.0f;
    const int n_grp = F * H;
    const int my_grp = active ? (f * H + h) : -1;

    #pragma unroll
    for (int l = 0; l <= L; ++l) {
        const float x0_l = active ? xb[l * xs2] : 0.0f;
        float gx0_l = 0.0f;
        float xm_l = 0.0f, xp_l = 0.0f, gxm_l = 0.0f, gxp_l = 0.0f;
        if (l >= 1) {
            xm_l = active ? xb[(L + l) * xs2] : 0.0f;
            xp_l = active ? xb[(2 * L + l) * xs2] : 0.0f;
        }
        const int base = l * l;
        #pragma unroll
        for (int j = 0; j < 2 * l + 1; ++j) {
            const int d = base + j;
            const float gpr = active ? (gpb[(long)d * c_wide] * s_resc[d]) : 0.0f;
            const float grb_v = gpr * a;
            const float r0 = rb[d];
            gx0_l += r0 * grb_v;
            const float s0 = reduce_to_c0<ONE_WARP>(grb_v * x0_l, smem, ping);
            if (c == 0) grb[d] = s0;
            float rb_val = r0 * x0_l;
            if (l >= 1) {
                const int dm = DIM + base - 1 + j;
                const int dp = 2 * DIM + base - 2 + j;
                const float rm = rb[dm];
                const float rp = rb[dp];
                gxm_l += rm * grb_v;
                gxp_l += rp * grb_v;
                const float sm_v = reduce_to_c0<ONE_WARP>(grb_v * xm_l, smem, ping);
                if (c == 0) grb[dm] = sm_v;
                const float sp_v = reduce_to_c0<ONE_WARP>(grb_v * xp_l, smem, ping);
                if (c == 0) grb[dp] = sp_v;
                rb_val += rm * xm_l + rp * xp_l;
            }
            ga_acc += gpr * rb_val;
        }
        if (active) {
            gxb[l * xs2] = gx0_l;
            if (l >= 1) {
                gxb[(L + l) * xs2] = gxm_l;
                gxb[(2 * L + l) * xs2] = gxp_l;
            }
        }
    }
    for (int g = 0; g < n_grp; ++g) {
        const float gs = reduce_to_c0<ONE_WARP>((my_grp == g) ? ga_acc : 0.0f, smem, ping);
        if (c == 0) galpha[e * n_grp + g] = gs;
    }
}

template <int L, bool ONE_WARP>
__device__ __forceinline__ void flash_2nd_gather_impl(
    const float* __restrict__ xl,
    const float* __restrict__ h_x,
    const float* __restrict__ runs,
    const float* __restrict__ h_runs,
    const float* __restrict__ resc,
    const float* __restrict__ alpha,
    const float* __restrict__ h_alpha,
    const long* __restrict__ order,
    const long* __restrict__ row_ptr,
    float* __restrict__ out,
    long N, int F, int Cf, int H,
    long xs0, long xs1, long xs2) {
    constexpr int DIM = (L + 1) * (L + 1);
    constexpr int NW = 3 * DIM - 2;
    const long n = ONE_WARP ? ((long)blockIdx.x * 8 + (threadIdx.x >> 5)) : (long)blockIdx.x;
    if (n >= N) return;
    const int c = ONE_WARP ? (threadIdx.x & 31) : threadIdx.x;
    const int c_wide = F * Cf;
    const bool active = (c < c_wide);
    const int f = active ? (c / Cf) : 0;
    const int cf = active ? (c - f * Cf) : 0;
    const int hd = Cf / H;
    const int h = active ? (cf / hd) : 0;

    float acc[DIM];
    #pragma unroll
    for (int d = 0; d < DIM; ++d) acc[d] = 0.0f;

    if (active) {
        const long start = row_ptr[n];
        const long end = row_ptr[n + 1];
        for (long i = start; i < end; ++i) {
            const long e = order[i];
            const float a = alpha[(e * F + f) * H + h];
            const float ha = h_alpha[(e * F + f) * H + h];
            const float* xb = xl + e * xs0 + (long)f * xs1 + cf;
            const float* hxb = h_x + e * xs0 + (long)f * xs1 + cf;
            const float* rb = runs + e * NW;
            const float* hrb = h_runs + e * NW;

            float x0[L + 1], hx0[L + 1], xm[L], hxm[L], xp[L], hxp[L];
            #pragma unroll
            for (int l = 0; l <= L; ++l) {
                x0[l] = xb[l * xs2];
                hx0[l] = hxb[l * xs2];
            }
            #pragma unroll
            for (int l = 1; l <= L; ++l) {
                xm[l - 1] = xb[(L + l) * xs2];
                hxm[l - 1] = hxb[(L + l) * xs2];
                xp[l - 1] = xb[(2 * L + l) * xs2];
                hxp[l - 1] = hxb[(2 * L + l) * xs2];
            }
            #pragma unroll
            for (int l = 0; l <= L; ++l) {
                const int base = l * l;
                const float c0 = a * hx0[l] + ha * x0[l];
                const float ax0 = a * x0[l];
                #pragma unroll
                for (int j = 0; j < 2 * l + 1; ++j) {
                    float v = rb[base + j] * c0 + hrb[base + j] * ax0;
                    if (l >= 1) {
                        const float cm = a * hxm[l - 1] + ha * xm[l - 1];
                        const float axm = a * xm[l - 1];
                        const float cp = a * hxp[l - 1] + ha * xp[l - 1];
                        const float axp = a * xp[l - 1];
                        v += rb[DIM + base - 1 + j] * cm + hrb[DIM + base - 1 + j] * axm;
                        v += rb[2 * DIM + base - 2 + j] * cp + hrb[2 * DIM + base - 2 + j] * axp;
                    }
                    acc[base + j] += v;
                }
            }
        }
        float* ob = out + n * (long)DIM * c_wide + c;
        #pragma unroll
        for (int d = 0; d < DIM; ++d) ob[(long)d * c_wide] = acc[d] * resc[d];
    }
}

template <int L, bool ONE_WARP>
__device__ __forceinline__ void flash_2nd_edge_impl(
    const float* __restrict__ gp,
    const float* __restrict__ xl,
    const float* __restrict__ h_x,
    const float* __restrict__ runs,
    const float* __restrict__ h_runs,
    const float* __restrict__ resc,
    const float* __restrict__ alpha,
    const float* __restrict__ h_alpha,
    const long* __restrict__ dst,
    float* __restrict__ d_x,
    float* __restrict__ d_runs,
    float* __restrict__ d_alpha,
    long E, int F, int Cf, int H,
    long xs0, long xs1, long xs2) {
    constexpr int DIM = (L + 1) * (L + 1);
    constexpr int NW = 3 * DIM - 2;
    const long e = ONE_WARP ? ((long)blockIdx.x * 8 + (threadIdx.x >> 5)) : (long)blockIdx.x;
    if (e >= E) return;
    const int c = ONE_WARP ? (threadIdx.x & 31) : threadIdx.x;
    const int c_wide = F * Cf;
    const bool active = (c < c_wide);
    const int f = active ? (c / Cf) : 0;
    const int cf = active ? (c - f * Cf) : 0;
    const int hd = Cf / H;
    const int h = active ? (cf / hd) : 0;
    const long n = dst[e];

    const float a = active ? alpha[(e * F + f) * H + h] : 0.0f;
    const float ha = active ? h_alpha[(e * F + f) * H + h] : 0.0f;
    const float* xb = xl + e * xs0 + (long)f * xs1 + (active ? cf : 0);
    const float* hxb = h_x + e * xs0 + (long)f * xs1 + (active ? cf : 0);
    const float* rb = runs + e * NW;
    const float* hrb = h_runs + e * NW;
    const float* gpb = gp + n * (long)DIM * c_wide + (active ? c : 0);
    float* dxb = d_x + e * xs0 + (long)f * xs1 + (active ? cf : 0);

    __shared__ float smem[ONE_WARP ? 1 : 16];
    __shared__ float s_resc[DIM];
    if (threadIdx.x < DIM) s_resc[threadIdx.x] = resc[threadIdx.x];
    __syncthreads();
    int ping = 0;
    float* drb = d_runs + e * NW;
    float da_acc = 0.0f;

    #pragma unroll 1
    for (int l = 0; l <= L; ++l) {
        const float x0_l = active ? xb[l * xs2] : 0.0f;
        const float hx0_l = active ? hxb[l * xs2] : 0.0f;
        float dx0_l = 0.0f;
        float xm_l = 0.0f, hxm_l = 0.0f, xp_l = 0.0f, hxp_l = 0.0f;
        float dxm_l = 0.0f, dxp_l = 0.0f;
        if (l >= 1) {
            xm_l = active ? xb[(L + l) * xs2] : 0.0f;
            hxm_l = active ? hxb[(L + l) * xs2] : 0.0f;
            xp_l = active ? xb[(2 * L + l) * xs2] : 0.0f;
            hxp_l = active ? hxb[(2 * L + l) * xs2] : 0.0f;
        }
        const int base = l * l;
        #pragma unroll
        for (int j = 0; j < 2 * l + 1; ++j) {
            const int d = base + j;
            const float gpr = active ? (gpb[(long)d * c_wide] * s_resc[d]) : 0.0f;
            const float r0 = rb[d];
            const float hr0 = hrb[d];
            dx0_l += gpr * (r0 * ha + hr0 * a);
            const float s0 = reduce_to_c0<ONE_WARP>(gpr * (ha * x0_l + a * hx0_l), smem, ping);
            if (c == 0) drb[d] = s0;
            float da_v = r0 * hx0_l + hr0 * x0_l;
            if (l >= 1) {
                const int dm = DIM + base - 1 + j;
                const int dp = 2 * DIM + base - 2 + j;
                const float rm = rb[dm];
                const float hrm = hrb[dm];
                const float rp = rb[dp];
                const float hrp = hrb[dp];
                dxm_l += gpr * (rm * ha + hrm * a);
                dxp_l += gpr * (rp * ha + hrp * a);
                const float sm_v = reduce_to_c0<ONE_WARP>(gpr * (ha * xm_l + a * hxm_l), smem, ping);
                if (c == 0) drb[dm] = sm_v;
                const float sp_v = reduce_to_c0<ONE_WARP>(gpr * (ha * xp_l + a * hxp_l), smem, ping);
                if (c == 0) drb[dp] = sp_v;
                da_v += rm * hxm_l + hrm * xm_l + rp * hxp_l + hrp * xp_l;
            }
            da_acc += gpr * da_v;
        }
        if (active) {
            dxb[l * xs2] = dx0_l;
            if (l >= 1) {
                dxb[(L + l) * xs2] = dxm_l;
                dxb[(2 * L + l) * xs2] = dxp_l;
            }
        }
    }

    const int n_grp = F * H;
    const int my_grp = active ? (f * H + h) : -1;
    for (int g = 0; g < n_grp; ++g) {
        const float gs = reduce_to_c0<ONE_WARP>((my_grp == g) ? da_acc : 0.0f, smem, ping);
        if (c == 0) d_alpha[e * n_grp + g] = gs;
    }
}


#define DEF_FLASH_L(L) \
extern "C" __global__ void flash_fwd_f32_l##L(const float* xl, const float* runs, const float* resc, const float* alpha, const long* order, const long* row_ptr, float* out, long N, int F, int Cf, int H, long xs0, long xs1, long xs2) { \
    flash_fwd_impl<L>(xl, runs, resc, alpha, order, row_ptr, out, N, F, Cf, H, xs0, xs1, xs2); \
} \
extern "C" __global__ void flash_bwd_f32_l##L(const float* gp, const float* xl, const float* runs, const float* resc, const float* alpha, const long* dst, float* gxl, float* gruns, float* galpha, long E, int F, int Cf, int H, long xs0, long xs1, long xs2) { \
    if (F * Cf <= 32) flash_bwd_impl<L, true>(gp, xl, runs, resc, alpha, dst, gxl, gruns, galpha, E, F, Cf, H, xs0, xs1, xs2); else flash_bwd_impl<L, false>(gp, xl, runs, resc, alpha, dst, gxl, gruns, galpha, E, F, Cf, H, xs0, xs1, xs2); \
} \
extern "C" __global__ void flash_2nd_gather_f32_l##L(const float* xl, const float* hx, const float* runs, const float* hruns, const float* resc, const float* alpha, const float* halpha, const long* order, const long* row_ptr, float* out, long N, int F, int Cf, int H, long xs0, long xs1, long xs2) { \
    if (F * Cf <= 32) flash_2nd_gather_impl<L, true>(xl, hx, runs, hruns, resc, alpha, halpha, order, row_ptr, out, N, F, Cf, H, xs0, xs1, xs2); else flash_2nd_gather_impl<L, false>(xl, hx, runs, hruns, resc, alpha, halpha, order, row_ptr, out, N, F, Cf, H, xs0, xs1, xs2); \
} \
extern "C" __global__ void flash_2nd_edge_f32_l##L(const float* gp, const float* xl, const float* hx, const float* runs, const float* hruns, const float* resc, const float* alpha, const float* halpha, const long* dst, float* dx, float* druns, float* dalpha, long E, int F, int Cf, int H, long xs0, long xs1, long xs2) { \
    if (F * Cf <= 32) flash_2nd_edge_impl<L, true>(gp, xl, hx, runs, hruns, resc, alpha, halpha, dst, dx, druns, dalpha, E, F, Cf, H, xs0, xs1, xs2); else flash_2nd_edge_impl<L, false>(gp, xl, hx, runs, hruns, resc, alpha, halpha, dst, dx, druns, dalpha, E, F, Cf, H, xs0, xs1, xs2); \
}

DEF_FLASH_L(1)
DEF_FLASH_L(2)
DEF_FLASH_L(3)
DEF_FLASH_L(4)
DEF_FLASH_L(5)
DEF_FLASH_L(6)
