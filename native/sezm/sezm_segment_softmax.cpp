#include <musa.h>
#include "sezm_mubin_load.h"
#include <cstdint>
#include <mutex>

namespace {
std::once_flag g_once;
MUmodule g_mod = nullptr;
MUfunction g_fwd = nullptr, g_bwd = nullptr, g_2nd = nullptr;

void init() {
    if (sezm_load_mubin(&g_mod, "sezm_segment_softmax.mubin", (void*)&init) != MUSA_SUCCESS) {
        g_mod = nullptr;
        return;
    }
    muModuleGetFunction(&g_fwd, g_mod, "seg_softmax_fwd_f32");
    muModuleGetFunction(&g_bwd, g_mod, "seg_softmax_bwd_f32");
    muModuleGetFunction(&g_2nd, g_mod, "seg_softmax_2nd_f32");
}
}  // namespace

extern "C" int seg_softmax_fwd_f32_launch(
    uintptr_t logits, uintptr_t env, uintptr_t null_logit, uintptr_t order, uintptr_t row_ptr,
    uintptr_t alpha, uintptr_t alpha_null, long N, int C, uintptr_t stream) {
    std::call_once(g_once, init);
    if (!g_fwd) return -1;
    void* args[] = {&logits, &env, &null_logit, &order, &row_ptr, &alpha, &alpha_null, &N, &C};
    return (int)muLaunchKernel(g_fwd, (unsigned)N, 1, 1, 32, 1, 1, 0, reinterpret_cast<MUstream>(stream), args, nullptr);
}

extern "C" int seg_softmax_bwd_f32_launch(
    uintptr_t alpha, uintptr_t alpha_null, uintptr_t galpha, uintptr_t env,
    uintptr_t order, uintptr_t row_ptr,
    uintptr_t glogit, uintptr_t genv, uintptr_t gnull, long N, int C, uintptr_t stream) {
    std::call_once(g_once, init);
    if (!g_bwd) return -1;
    void* args[] = {&alpha, &alpha_null, &galpha, &env, &order, &row_ptr, &glogit, &genv, &gnull, &N, &C};
    return (int)muLaunchKernel(g_bwd, (unsigned)N, 1, 1, 32, 1, 1, 0, reinterpret_cast<MUstream>(stream), args, nullptr);
}

extern "C" int seg_softmax_2nd_f32_launch(
    uintptr_t alpha, uintptr_t alpha_null, uintptr_t galpha,
    uintptr_t hlogit, uintptr_t henv, uintptr_t hnull, uintptr_t env,
    uintptr_t order, uintptr_t row_ptr,
    uintptr_t dgalpha, uintptr_t dlogit, uintptr_t denv, uintptr_t dnull,
    long N, int C, uintptr_t stream) {
    std::call_once(g_once, init);
    if (!g_2nd) return -1;
    void* args[] = {&alpha, &alpha_null, &galpha, &hlogit, &henv, &hnull, &env, &order, &row_ptr, &dgalpha, &dlogit, &denv, &dnull, &N, &C};
    return (int)muLaunchKernel(g_2nd, (unsigned)N, 1, 1, 32, 1, 1, 0, reinterpret_cast<MUstream>(stream), args, nullptr);
}
