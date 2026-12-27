#pragma once

#include <mlx/mlx.h>

#include <cstdint>
#include <tuple>

#include "ltxhdr/types.h"

namespace ltxhdr {

namespace mx = mlx::core;

// ---------------------------------------------------------------------------
// HDR-Specific Pixel-Space Metal Kernels (strictly MathMode::Safe, 64-bit ulong)
// ---------------------------------------------------------------------------

// 1. Fused IDT + Centered Mirror/Reflect Pad + ACEScct [-1, 1] -> FP32 (or FP16; never BF16!)
//    Input:  rgb (F, H, W, 3) float32
//    Output: vae_in (1, F, pad_h, pad_w, 3) out_dtype (float32 default)
//    Safe for tiny dims (dim<=1 -> 0, replicate fallback when pad >= dim) & sanitizes NaN/Inf.
mx::array fusedSdrToAcescctReflectPadMetal(
    const mx::array& rgb_fhw3,
    int pad_h,
    int pad_w,
    int pad_top,
    int pad_left,
    InputColorSpace input_cs,
    mx::Dtype out_dtype = mx::float32);

// 2. Fused DiffVAE Unpatchify (4x4, W-before-H) -> ACEScct [0, 1] FP32 (NaN-preserving).
//    Input:  raw48 (1, F, H/4, W/4, 48) float32
//    Output: acescct (F, H, W, 3) float32
mx::array fusedVaeUnpatchifyAcescctMetal(const mx::array& raw48_fp32);

// 3. Fused Untiled DiffVAE Unpatchify + Spatial Crop + ACEScct -> Scene-Linear ACEScg FP32.
//    Input:  raw48 (1, F, H/4, W/4, 48) float32
//    Output: acescg (F, crop_h, crop_w, 3) float32
mx::array fusedVaeUnpatchifyAcescgCropMetal(
    const mx::array& raw48_fp32,
    int crop_top,
    int crop_left,
    int crop_h,
    int crop_w);

// 4. Fused Post-Blend Spatial Crop + ACEScct [0, 1] -> Scene-Linear ACEScg FP32 (for tiled DiffVAE).
//    Input:  acescct (F, pad_h, pad_w, 3) float32
//    Output: acescg (F, crop_h, crop_w, 3) float32
mx::array fusedAcescctToAcescgCropMetal(
    const mx::array& acescct_fhw3,
    int crop_top,
    int crop_left,
    int crop_h,
    int crop_w);

// ---------------------------------------------------------------------------
// DiffVAE / VAE Encoder Custom Metal Kernels (Dtype-Polymorphic: BF16 / FP16 / FP32)
// ---------------------------------------------------------------------------

// 5. Custom Metal 3D Shift-Clamped Neighborhood Attention (HD=64, 16t/q, unroll4).
//    Reads Q, K, V in (B, NH, T, H, W, 64) [bf16/fp16/fp32], writes (B, T, H, W, NH, 64).
mx::array na3dMetal(
    const mx::array& q,
    const mx::array& k,
    const mx::array& v,
    int kt,
    int kh,
    int kw);

// 6. Fused DiffVAE QKV Bias + Per-Head 64-dim RMSNorm + Q Scale (0.125) + 3D GPT-J RoPE + Transpose.
std::tuple<mx::array, mx::array, mx::array> fusedVaeQkvNormRope3d(
    const mx::array& qkv_raw,
    const mx::array& qkv_bias,
    const mx::array& q_norm_w,
    const mx::array& k_norm_w,
    const mx::array& cos_t,
    const mx::array& sin_t,
    const mx::array& cos_h,
    const mx::array& sin_h,
    const mx::array& cos_w,
    const mx::array& sin_w,
    int num_heads);

// 7. Fused SwiGLU Activation (zero split, FP32 internal sigmoid*gate*up, supports BF16/FP16/FP32).
//    Input: gate_up (..., 2*D) -> Output: (..., D) same dtype.
mx::array fusedSwiGluMetal(const mx::array& gate_up);

// 8. Fused VAE Encoder PixelNorm (eps=1e-8) + SiLU (supports BF16/FP16/FP32).
mx::array fusedPixelNormSilu(const mx::array& x);

// 9. Fused DiffVAE Stage-5 Context Add + Folded RMSNorm + Shift (C=256, supports BF16/FP16/FP32).
std::pair<mx::array, mx::array> fusedStage5CtxNormShift(
    const mx::array& x,
    const mx::array& ctx_proj,
    const mx::array& norm_w_folded,
    const mx::array& shift);

// ---------------------------------------------------------------------------
// DiT Video-Only Fused Metal Kernels (BF16, 64-bit safe grids)
// ---------------------------------------------------------------------------

mx::array fusedAdalnRmsNorm2Mode(
    const mx::array& x,
    const mx::array& shift,
    const mx::array& scale,
    uint32_t n_target);

mx::array fusedResidualGate2Mode(
    const mx::array& x,
    const mx::array& delta,
    const mx::array& gate,
    uint32_t n_target);

std::tuple<mx::array, mx::array, mx::array, mx::array> fusedDitAttn1QkvgNormRope(
    const mx::array& qkvg,
    const mx::array& bias,
    const mx::array& q_norm_w,
    const mx::array& k_norm_w,
    const mx::array& cos_tok,
    const mx::array& sin_tok,
    uint32_t n_target);

std::pair<mx::array, mx::array> fusedDitAttn2QgNorm(
    const mx::array& qg,
    const mx::array& bias,
    const mx::array& q_norm_w);

std::pair<mx::array, mx::array> fusedDitAttn2KvNorm(
    const mx::array& kv,
    const mx::array& bias,
    const mx::array& k_norm_w);

mx::array fusedSdpaGateTranspose(
    const mx::array& sdpa_out,
    const mx::array& gate_logits);

// 10. Fused DiT Output Two-Pass LayerNorm + AdaLN Modulation (target tokens only).
//     hidden: (N_total, 4096) bf16, out_shift/out_scale: (1, 4096) bf16 -> (n_target, 4096) bf16.
mx::array fusedDitFinalNormAdalnMetal(
    const mx::array& hidden,
    const mx::array& out_shift,
    const mx::array& out_scale,
    uint32_t n_target);

// 11. Fused DiT Prompt AdaLN Modulation: text * (1 + scale) + shift -> (Nt, 4096) bf16.
mx::array fusedDitPromptModulateMetal(
    const mx::array& text_bf16,
    const mx::array& vp_shift,
    const mx::array& vp_scale);

}  // namespace ltxhdr
