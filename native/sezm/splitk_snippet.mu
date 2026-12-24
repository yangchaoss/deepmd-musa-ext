
// Deterministic 2-stage batched Split-K GEMM: C = A^T * B (+ C if accumulate)
// A: (batch, K, m) stride_row=lda, stride_batch=sa
// B: (batch, K, n) stride_row=ldb, stride_batch=sb
// C: (batch, m, n) stride_row=ldc, stride_batch=sc
// part: (batch, SK, m, n) contiguous
extern "C" __global__ void gemm_tn_splitk_s1_f32(
    const float* __restrict__ A,
    const float* __restrict__ B,
    float* __restrict__ part,
    int batch, long m, long n, long K,
    long lda, long ldb, long sa, long sb, int sk_count) {
    const int tx = threadIdx.x & 15;
    const int ty = threadIdx.x >> 4; // 0..15, total 256 threads
    const int tiles_n = (int)((n + 15) >> 4);
    const int tm = blockIdx.x / tiles_n;
    const int tn = blockIdx.x - tm * tiles_n;
    const int row = tm * 16 + ty;
    const int col = tn * 16 + tx;
    const int b = blockIdx.y / sk_count;
    const int sk = blockIdx.y - b * sk_count;
    if (b >= batch) return;

    const long k_per = (K + sk_count - 1) / sk_count;
    const long k0 = (long)sk * k_per;
    const long k1 = (k0 + k_per < K) ? (k0 + k_per) : K;

    const float* Ab = A + (long)b * sa;
    const float* Bb = B + (long)b * sb;
    __shared__ float sA[16][17];
    __shared__ float sB[16][17];

    float acc = 0.0f;
    // Wait: coalesced load: ty iterates over k-slice (0..15), tx iterates over col/row (0..15)
    const int row_load = tm * 16 + tx;
    const int col_load = tn * 16 + tx;
    for (long kb = k0; kb < k1; kb += 16) {
        const long k = kb + ty;
        sA[ty][tx] = (k < k1 && row_load < m) ? Ab[k * lda + row_load] : 0.0f;
        sB[ty][tx] = (k < k1 && col_load < n) ? Bb[k * ldb + col_load] : 0.0f;
        __syncthreads();
        #pragma unroll
        for (int kk = 0; kk < 16; ++kk) {
            acc += sA[kk][ty] * sB[kk][tx];
        }
        __syncthreads();
    }
    if (row < m && col < n) {
        const long out_idx = (((long)b * sk_count + sk) * m + row) * n + col;
        part[out_idx] = acc;
    }
}

extern "C" __global__ void gemm_tn_splitk_s2_f32(
    const float* __restrict__ part,
    float* __restrict__ C,
    int batch, long m, long n, long ldc, long sc,
    int sk_count, int accumulate) {
    const long total = (long)batch * m * n;
    const long idx = (long)blockIdx.x * 256 + threadIdx.x;
    if (idx >= total) return;
    const long mn = m * n;
    const int b = (int)(idx / mn);
    const long rem = idx - (long)b * mn;
    const long row = rem / n;
    const long col = rem - row * n;

    float sum = 0.0f;
    const long b_off = (long)b * sk_count * mn + rem;
    for (int sk = 0; sk < sk_count; ++sk) {
        sum += part[b_off + (long)sk * mn];
    }
    float* c_ptr = C + (long)b * sc + row * ldc + col;
    *c_ptr = accumulate ? (*c_ptr + sum) : sum;
}
