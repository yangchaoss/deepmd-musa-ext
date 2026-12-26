#include <torch/torch.h>
#include <cstdint>

static int bmm_native_bf16_cb(
    uintptr_t A, uintptr_t B, uintptr_t C, uintptr_t D,
    int batch, long M, long N, long K,
    long lda, long ldb, long ldc, long ldd,
    long sa, long sb, long sc, long sd,
    int trans_b, int add, uintptr_t workspace, size_t ws_bytes, uintptr_t stream) {
    (void)workspace; (void)ws_bytes; (void)stream;
    auto opt = torch::TensorOptions().device(c10::Device(c10::DeviceType::PrivateUse1, 0)).dtype(torch::kBFloat16);
    if (batch == 1) {
        auto tA = torch::from_blob((void*)A, {M, K}, {lda, 1}, opt);
        auto tB = trans_b
            ? torch::from_blob((void*)B, {N, K}, {ldb, 1}, opt).t()
            : torch::from_blob((void*)B, {K, N}, {ldb, 1}, opt);
        auto tD = torch::from_blob((void*)D, {M, N}, {ldd, 1}, opt);
        if (add) {
            auto tC = torch::from_blob((void*)C, {M, N}, {ldc, 1}, opt);
            torch::addmm_out(tD, tC, tA, tB);
        } else {
            torch::mm_out(tD, tA, tB);
        }
        return 0;
    }
    auto tA = torch::from_blob((void*)A, {batch, M, K}, {sa, lda, 1}, opt).contiguous();
    auto tB = (trans_b
        ? torch::from_blob((void*)B, {batch, N, K}, {sb, ldb, 1}, opt).transpose(1, 2)
        : torch::from_blob((void*)B, {batch, K, N}, {sb, ldb, 1}, opt)).contiguous();
    auto tD = torch::from_blob((void*)D, {batch, M, N}, {sd, ldd, 1}, opt);
    auto out = add
        ? torch::baddbmm(torch::from_blob((void*)C, {batch, M, N}, {sc, ldc, 1}, opt).contiguous(), tA, tB)
        : torch::bmm(tA, tB);
    tD.copy_(out);
    return 0;
}

static int wgrad_native_bf16_cb(
    uintptr_t A, uintptr_t B, uintptr_t C,
    int batch, long m, long n, long K,
    long lda, long ldb, long ldc,
    long sa, long sb, long sc,
    int accumulate, uintptr_t workspace, size_t ws_bytes, uintptr_t stream) {
    (void)workspace; (void)ws_bytes; (void)stream;
    auto opt = torch::TensorOptions().device(c10::Device(c10::DeviceType::PrivateUse1, 0)).dtype(torch::kBFloat16);
    if (batch == 1) {
        auto tA = torch::from_blob((void*)A, {K, m}, {lda, 1}, opt).t();
        auto tB = torch::from_blob((void*)B, {K, n}, {ldb, 1}, opt);
        auto tC = torch::from_blob((void*)C, {m, n}, {ldc, 1}, opt);
        if (accumulate) {
            torch::addmm_out(tC, tC, tA, tB);
        } else {
            torch::mm_out(tC, tA, tB);
        }
        return 0;
    }
    auto tA = torch::from_blob((void*)A, {batch, K, m}, {sa, lda, 1}, opt).transpose(1, 2).contiguous();
    auto tB = torch::from_blob((void*)B, {batch, K, n}, {sb, ldb, 1}, opt).contiguous();
    auto tC = torch::from_blob((void*)C, {batch, m, n}, {sc, ldc, 1}, opt);
    auto out = accumulate
        ? torch::baddbmm(tC.contiguous(), tA, tB)
        : torch::bmm(tA, tB);
    tC.copy_(out);
    return 0;
}

extern "C" uintptr_t get_bmm_native_bf16_cb() { return (uintptr_t)&bmm_native_bf16_cb; }
extern "C" uintptr_t get_wgrad_native_bf16_cb() { return (uintptr_t)&wgrad_native_bf16_cb; }
