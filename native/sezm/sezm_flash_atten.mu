struct _musa_dim3 { int x, y, z; };
#define threadIdx (_musa_dim3{TID_X, TID_Y, 0})
#define blockIdx  (_musa_dim3{BID_X, BID_Y, 0})
#define blockDim  (_musa_dim3{BDIM_X, BDIM_Y, 1})
#define gridDim   (_musa_dim3{GDIM_X, 1, 1})
static __device__ __forceinline__ float __shfl_down_sync(unsigned mask, float v, unsigned delta) {
    (void)mask; union { float f; int i; } u, o; u.f = v; o.i = __musa_shfl_down_sync_i32(u.i, delta, 32); return o.f;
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

template <int L>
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
    const long e = blockIdx.x;
    if (e >= E) return;
    const int c = threadIdx.x;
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

    float x0[L + 1], xm[L], xp[L];
    float gx0[L + 1], gxm[L], gxp[L];
    #pragma unroll
    for (int l = 0; l <= L; ++l) {
        x0[l] = active ? xb[l * xs2] : 0.0f;
        gx0[l] = 0.0f;
    }
    #pragma unroll
    for (int l = 1; l <= L; ++l) {
        xm[l - 1] = active ? xb[(L + l) * xs2] : 0.0f;
        xp[l - 1] = active ? xb[(2 * L + l) * xs2] : 0.0f;
        gxm[l - 1] = 0.0f;
        gxp[l - 1] = 0.0f;
    }

    __shared__ float smem[8];
    float* grb = gruns + e * NW;
    float ga_acc = 0.0f;

    #pragma unroll
    for (int l = 0; l <= L; ++l) {
        const int base = l * l;
        #pragma unroll
        for (int j = 0; j < 2 * l + 1; ++j) {
            const int d = base + j;
            const float gpr = active ? (gpb[(long)d * c_wide] * resc[d]) : 0.0f;
            const float grb_v = gpr * a;
            const float r0 = rb[base + j];
            gx0[l] += r0 * grb_v;
            const float s0 = block_sum(grb_v * x0[l], smem);
            if (c == 0) grb[base + j] = s0;
            float rb_val = r0 * x0[l];
            if (l >= 1) {
                const float rm = rb[DIM + base - 1 + j];
                const float rp = rb[2 * DIM + base - 2 + j];
                gxm[l - 1] += rm * grb_v;
                gxp[l - 1] += rp * grb_v;
                const float sm_v = block_sum(grb_v * xm[l - 1], smem);
                if (c == 0) grb[DIM + base - 1 + j] = sm_v;
                const float sp_v = block_sum(grb_v * xp[l - 1], smem);
                if (c == 0) grb[2 * DIM + base - 2 + j] = sp_v;
                rb_val += rm * xm[l - 1] + rp * xp[l - 1];
            }
            ga_acc += gpr * rb_val;
        }
    }

    if (active) {
        float* gxb = gxl + e * xs0 + (long)f * xs1 + cf;
        #pragma unroll
        for (int l = 0; l <= L; ++l) gxb[l * xs2] = gx0[l];
        #pragma unroll
        for (int l = 1; l <= L; ++l) {
            gxb[(L + l) * xs2] = gxm[l - 1];
            gxb[(2 * L + l) * xs2] = gxp[l - 1];
        }
    }
    const int n_grp = F * H;
    const int my_grp = active ? (f * H + h) : -1;
    for (int g = 0; g < n_grp; ++g) {
        const float gs = block_sum((my_grp == g) ? ga_acc : 0.0f, smem);
        if (c == 0) galpha[e * n_grp + g] = gs;
    }
}

template <int L>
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

template <int L>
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
    const long e = blockIdx.x;
    if (e >= E) return;
    const int c = threadIdx.x;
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

    float x0[L + 1], hx0[L + 1], xm[L], hxm[L], xp[L], hxp[L];
    float dx0[L + 1], dxm[L], dxp[L];
    #pragma unroll
    for (int l = 0; l <= L; ++l) {
        x0[l] = active ? xb[l * xs2] : 0.0f;
        hx0[l] = active ? hxb[l * xs2] : 0.0f;
        dx0[l] = 0.0f;
    }
    #pragma unroll
    for (int l = 1; l <= L; ++l) {
        xm[l - 1] = active ? xb[(L + l) * xs2] : 0.0f;
        hxm[l - 1] = active ? hxb[(L + l) * xs2] : 0.0f;
        xp[l - 1] = active ? xb[(2 * L + l) * xs2] : 0.0f;
        hxp[l - 1] = active ? hxb[(2 * L + l) * xs2] : 0.0f;
        dxm[l - 1] = 0.0f;
        dxp[l - 1] = 0.0f;
    }

    __shared__ float smem[8];
    float* drb = d_runs + e * NW;
    float da_acc = 0.0f;

    #pragma unroll
    for (int l = 0; l <= L; ++l) {
        const int base = l * l;
        #pragma unroll
        for (int j = 0; j < 2 * l + 1; ++j) {
            const int d = base + j;
            const float gpr = active ? (gpb[(long)d * c_wide] * resc[d]) : 0.0f;
            const float r0 = rb[base + j];
            const float hr0 = hrb[base + j];
            dx0[l] += gpr * (r0 * ha + hr0 * a);
            const float s0 = block_sum(gpr * (ha * x0[l] + a * hx0[l]), smem);
            if (c == 0) drb[base + j] = s0;
            float da_v = r0 * hx0[l] + hr0 * x0[l];
            if (l >= 1) {
                const float rm = rb[DIM + base - 1 + j];
                const float hrm = hrb[DIM + base - 1 + j];
                const float rp = rb[2 * DIM + base - 2 + j];
                const float hrp = hrb[2 * DIM + base - 2 + j];
                dxm[l - 1] += gpr * (rm * ha + hrm * a);
                dxp[l - 1] += gpr * (rp * ha + hrp * a);
                const float sm_v = block_sum(gpr * (ha * xm[l - 1] + a * hxm[l - 1]), smem);
                if (c == 0) drb[DIM + base - 1 + j] = sm_v;
                const float sp_v = block_sum(gpr * (ha * xp[l - 1] + a * hxp[l - 1]), smem);
                if (c == 0) drb[2 * DIM + base - 2 + j] = sp_v;
                da_v += rm * hxm[l - 1] + hrm * xm[l - 1] + rp * hxp[l - 1] + hrp * xp[l - 1];
            }
            da_acc += gpr * da_v;
        }
    }

    if (active) {
        float* dxb = d_x + e * xs0 + (long)f * xs1 + cf;
        #pragma unroll
        for (int l = 0; l <= L; ++l) dxb[l * xs2] = dx0[l];
        #pragma unroll
        for (int l = 1; l <= L; ++l) {
            dxb[(L + l) * xs2] = dxm[l - 1];
            dxb[(2 * L + l) * xs2] = dxp[l - 1];
        }
    }
    const int n_grp = F * H;
    const int my_grp = active ? (f * H + h) : -1;
    for (int g = 0; g < n_grp; ++g) {
        const float gs = block_sum((my_grp == g) ? da_acc : 0.0f, smem);
        if (c == 0) d_alpha[e * n_grp + g] = gs;
    }
}

#define DEF_FLASH_L(L) \
extern "C" __global__ void flash_fwd_f32_l##L(const float* xl, const float* runs, const float* resc, const float* alpha, const long* order, const long* row_ptr, float* out, long N, int F, int Cf, int H, long xs0, long xs1, long xs2) { \
    flash_fwd_impl<L>(xl, runs, resc, alpha, order, row_ptr, out, N, F, Cf, H, xs0, xs1, xs2); \
} \
extern "C" __global__ void flash_bwd_f32_l##L(const float* gp, const float* xl, const float* runs, const float* resc, const float* alpha, const long* dst, float* gxl, float* gruns, float* galpha, long E, int F, int Cf, int H, long xs0, long xs1, long xs2) { \
    flash_bwd_impl<L>(gp, xl, runs, resc, alpha, dst, gxl, gruns, galpha, E, F, Cf, H, xs0, xs1, xs2); \
} \
extern "C" __global__ void flash_2nd_gather_f32_l##L(const float* xl, const float* hx, const float* runs, const float* hruns, const float* resc, const float* alpha, const float* halpha, const long* order, const long* row_ptr, float* out, long N, int F, int Cf, int H, long xs0, long xs1, long xs2) { \
    flash_2nd_gather_impl<L>(xl, hx, runs, hruns, resc, alpha, halpha, order, row_ptr, out, N, F, Cf, H, xs0, xs1, xs2); \
} \
extern "C" __global__ void flash_2nd_edge_f32_l##L(const float* gp, const float* xl, const float* hx, const float* runs, const float* hruns, const float* resc, const float* alpha, const float* halpha, const long* dst, float* dx, float* druns, float* dalpha, long E, int F, int Cf, int H, long xs0, long xs1, long xs2) { \
    flash_2nd_edge_impl<L>(gp, xl, hx, runs, hruns, resc, alpha, halpha, dst, dx, druns, dalpha, E, F, Cf, H, xs0, xs1, xs2); \
}

DEF_FLASH_L(1)
DEF_FLASH_L(2)
DEF_FLASH_L(3)
DEF_FLASH_L(4)
DEF_FLASH_L(5)
DEF_FLASH_L(6)
