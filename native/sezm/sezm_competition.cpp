#include <musa.h>
#include "sezm_mubin_load.h"
#include <cstdint>
#include <mutex>

namespace {

std::once_flag g_once;
MUmodule g_mod = nullptr;
MUfunction g_fwd = nullptr;
MUfunction g_bwd = nullptr;
MUfunction g_bwd2 = nullptr;

void init() {
    if (sezm_load_mubin(&g_mod, "sezm_competition.mubin", (void*)&init) != MUSA_SUCCESS) {
        g_mod = nullptr;
        return;
    }
    muModuleGetFunction(&g_fwd, g_mod, "competition_fwd_f32");
    muModuleGetFunction(&g_bwd, g_mod, "competition_bwd_f32");
    muModuleGetFunction(&g_bwd2, g_mod, "competition_bwd2_f32");
}

}  // namespace

extern "C" int competition_fwd_f32_launch(
    uintptr_t u0, uintptr_t w_fc, uintptr_t bias, uintptr_t norm_scale, uintptr_t alpha,
    long n_edge, int n_focus, int cf, int row_w,
    float inv_tau, float label_smoothing, uint8_t has_bias, float norm_eps, uintptr_t stream) {
    std::call_once(g_once, init);
    if (!g_fwd) return -1;
    void* args[] = {&u0, &w_fc, &bias, &norm_scale, &alpha, &n_edge, &n_focus, &cf, &row_w, &inv_tau, &label_smoothing, &has_bias, &norm_eps};
    unsigned block = (unsigned)(32 * n_focus);
    return (int)muLaunchKernel(g_fwd, (unsigned)n_edge, 1, 1, block, 1, 1, 0, reinterpret_cast<MUstream>(stream), args, nullptr);
}

extern "C" int competition_bwd_f32_launch(
    uintptr_t grad_u0, uintptr_t u0, uintptr_t w_fc, uintptr_t norm_scale,
    uintptr_t alpha, uintptr_t grad_alpha_mix, uintptr_t h_alpha, uintptr_t grad_logit,
    long n_edge, int n_focus, int cf, int row_w,
    double inv_tau, double label_smoothing, double norm_eps, uintptr_t stream) {
    std::call_once(g_once, init);
    if (!g_bwd) return -1;
    int need = n_focus * cf;
    unsigned block = 32;
    while ((int)block < need && block < 256) block <<= 1;
    void* args[] = {&grad_u0, &u0, &w_fc, &norm_scale, &alpha, &grad_alpha_mix, &h_alpha, &grad_logit, &n_edge, &n_focus, &cf, &row_w, &inv_tau, &label_smoothing, &norm_eps};
    return (int)muLaunchKernel(g_bwd, (unsigned)n_edge, 1, 1, block, 1, 1, 0, reinterpret_cast<MUstream>(stream), args, nullptr);
}

extern "C" int competition_bwd2_f32_launch(
    uintptr_t u0, uintptr_t h_gu0, uintptr_t w_fc, uintptr_t norm_scale,
    uintptr_t alpha, uintptr_t grad_alpha_mix,
    uintptr_t ggxl_scale, uintptr_t galpha_head,
    uintptr_t gwfc2, uintptr_t gscale2, uintptr_t gu0_head, uintptr_t grad_u0_use,
    long n_edge, int n_focus, int cf, int row_w,
    double inv_tau, double label_smoothing, double norm_eps, uintptr_t stream) {
    std::call_once(g_once, init);
    if (!g_bwd2) return -1;
    void* args[] = {
        &u0, &h_gu0, &w_fc, &norm_scale, &alpha, &grad_alpha_mix,
        &ggxl_scale, &galpha_head, &gwfc2, &gscale2, &gu0_head, &grad_u0_use,
        &n_edge, &n_focus, &cf, &row_w, &inv_tau, &label_smoothing, &norm_eps
    };
    unsigned block = (unsigned)(32 * n_focus);
    unsigned grid = (unsigned)(n_edge < 4096 ? n_edge : 4096);
    return (int)muLaunchKernel(g_bwd2, grid, 1, 1, block, 1, 1, 0, reinterpret_cast<MUstream>(stream), args, nullptr);
}
