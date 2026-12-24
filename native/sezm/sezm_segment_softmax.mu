struct _musa_dim3 { int x, y, z; };
#define threadIdx (_musa_dim3{TID_X, TID_Y, 0})
#define blockIdx  (_musa_dim3{BID_X, BID_Y, 0})
#define blockDim  (_musa_dim3{BDIM_X, BDIM_Y, 1})
#define gridDim   (_musa_dim3{GDIM_X, 1, 1})
static __device__ __forceinline__ float dpa_expf(float x) { return expf(x); }
static __device__ __forceinline__ float dpa_logf(float x) { return __musa_log2_f(x) * 0.6931471805599453f; }
static __device__ __forceinline__ float __shfl_down_sync(unsigned mask, float v, unsigned delta) {
    (void)mask; union { float f; int i; } u, o; u.f = v; o.i = __musa_shfl_down_sync_i32(u.i, delta, 32); return o.f;
}

extern "C" __global__ void seg_softmax_fwd_f32(
    const float* __restrict__ logits,
    const float* __restrict__ env,
    const float* __restrict__ null_logit,
    const long* __restrict__ order,
    const long* __restrict__ row_ptr,
    float* __restrict__ alpha,
    float* __restrict__ alpha_null,
    long N, int C) {
    const long n = blockIdx.x;
    if (n >= N) return;
    const int c = threadIdx.x;
    const bool active = (c < C);
    const long start = row_ptr[n];
    const long end = row_ptr[n + 1];

    const float nl = active ? null_logit[c] : -1e38f;
    float m = nl;
    for (long i = start; i < end; ++i) {
        const long e = order[i];
        const float ev = env[e];
        if (active && ev > 0.0f) {
            const float eff = logits[e * (long)C + c] + 2.0f * dpa_logf(ev);
            if (eff > m) m = eff;
        }
    }
    float denom = active ? dpa_expf(nl - m) : 1.0f;
    for (long i = start; i < end; ++i) {
        const long e = order[i];
        const float ev = env[e];
        if (active && ev > 0.0f) {
            const float eff = logits[e * (long)C + c] + 2.0f * dpa_logf(ev);
            denom += dpa_expf(eff - m);
        }
    }
    if (active) {
        alpha_null[n * (long)C + c] = dpa_expf(nl - m) / denom;
    }
    for (long i = start; i < end; ++i) {
        const long e = order[i];
        const float ev = env[e];
        if (active) {
            if (ev > 0.0f) {
                const float eff = logits[e * (long)C + c] + 2.0f * dpa_logf(ev);
                alpha[e * (long)C + c] = dpa_expf(eff - m) / denom;
            } else {
                alpha[e * (long)C + c] = 0.0f;
            }
        }
    }
}

extern "C" __global__ void seg_softmax_bwd_f32(
    const float* __restrict__ alpha,
    const float* __restrict__ alpha_null,
    const float* __restrict__ galpha,
    const float* __restrict__ env,
    const long* __restrict__ order,
    const long* __restrict__ row_ptr,
    float* __restrict__ glogit,
    float* __restrict__ genv,
    float* __restrict__ gnull,
    long N, int C) {
    const long n = blockIdx.x;
    if (n >= N) return;
    const int c = threadIdx.x;
    const bool active = (c < C);
    const long start = row_ptr[n];
    const long end = row_ptr[n + 1];

    float S = 0.0f;
    for (long i = start; i < end; ++i) {
        const long e = order[i];
        if (active) {
            S += alpha[e * (long)C + c] * galpha[e * (long)C + c];
        }
    }
    if (active) {
        gnull[n * (long)C + c] = -alpha_null[n * (long)C + c] * S;
    }
    for (long i = start; i < end; ++i) {
        const long e = order[i];
        const float ev = env[e];
        float gl = 0.0f;
        if (active) {
            gl = alpha[e * (long)C + c] * (galpha[e * (long)C + c] - S);
            glogit[e * (long)C + c] = gl;
        }
        float sum_gl = gl;
        for (int off = 16; off > 0; off >>= 1) {
            sum_gl += __shfl_down_sync(0xffffffff, sum_gl, off);
        }
        if (c == 0) {
            genv[e] = (ev > 0.0f) ? (sum_gl * 2.0f / ev) : 0.0f;
        }
    }
}

extern "C" __global__ void seg_softmax_2nd_f32(
    const float* __restrict__ alpha,
    const float* __restrict__ alpha_null,
    const float* __restrict__ galpha,
    const float* __restrict__ hlogit,
    const float* __restrict__ henv,
    const float* __restrict__ hnull,
    const float* __restrict__ env,
    const long* __restrict__ order,
    const long* __restrict__ row_ptr,
    float* __restrict__ dgalpha,
    float* __restrict__ dlogit,
    float* __restrict__ denv,
    float* __restrict__ dnull,
    long N, int C) {
    const long n = blockIdx.x;
    if (n >= N) return;
    const int c = threadIdx.x;
    const bool active = (c < C);
    const long start = row_ptr[n];
    const long end = row_ptr[n + 1];

    float S = 0.0f, T = 0.0f, U = 0.0f;
    for (long i = start; i < end; ++i) {
        const long e = order[i];
        const float ev = env[e];
        if (active) {
            const float a = alpha[e * (long)C + c];
            const float ga = galpha[e * (long)C + c];
            const float he = hlogit[e * (long)C + c] + ((ev > 0.0f) ? (henv[e] * 2.0f / ev) : 0.0f);
            S += a * ga;
            T += a * he;
            U += a * he * ga;
        }
    }
    const float an = active ? alpha_null[n * (long)C + c] : 0.0f;
    const float hn = active ? hnull[c] : 0.0f;
    const float h0a0 = hn * an;
    const float Q = U - 2.0f * T * S - 2.0f * h0a0 * S;
    if (active) {
        dnull[n * (long)C + c] = an * (-hn * S - Q);
    }
    for (long i = start; i < end; ++i) {
        const long e = order[i];
        const float ev = env[e];
        float dl = 0.0f, gl = 0.0f;
        if (active) {
            const float a = alpha[e * (long)C + c];
            const float ga = galpha[e * (long)C + c];
            const float he = hlogit[e * (long)C + c] + ((ev > 0.0f) ? (henv[e] * 2.0f / ev) : 0.0f);
            dgalpha[e * (long)C + c] = a * (he - T - h0a0);
            const float qe = he * ga - he * S - (T + h0a0) * ga;
            dl = a * (qe - Q);
            gl = a * (ga - S);
            dlogit[e * (long)C + c] = dl;
        }
        float sum_dl = dl;
        float sum_gl = gl;
        for (int off = 16; off > 0; off >>= 1) {
            sum_dl += __shfl_down_sync(0xffffffff, sum_dl, off);
            sum_gl += __shfl_down_sync(0xffffffff, sum_gl, off);
        }
        if (c == 0) {
            denv[e] = (ev > 0.0f) ? (sum_dl * 2.0f / ev - henv[e] * sum_gl * 2.0f / (ev * ev)) : 0.0f;
        }
    }
}
