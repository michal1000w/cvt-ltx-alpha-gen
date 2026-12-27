#pragma once

#include <mlx/mlx.h>

#include <cstdint>
#include <tuple>
#include <utility>

#include "ltxfx/types.h"

namespace ltxfx {

namespace mx = mlx::core;

// ---------------------------------------------------------------------------
// Pixel-Space, Mask Morphology & Latent Mask Metal Kernels (MathMode::Safe, 64-bit ulong)
// ---------------------------------------------------------------------------

// 1. Fused RGB [0, 1] -> [-1, 1] + Centered Mirror/Reflect Pad.
mx::array fusedRgbReflectPadMetal(
    const mx::array& rgb_fhw3,
    int pad_h,
    int pad_w,
    int pad_top,
    int pad_left,
    mx::Dtype out_dtype = mx::bfloat16);

// 2. Bidirectional Separable 1D Mask Morphology on GPU (64-bit safe, MathMode::Safe).
//    radius_px > 0: dilation (max-filter); radius_px < 0: erosion (min-filter); 0: clamp [0, 1].
mx::array morphMaskSeparableMetal(const mx::array& mask_fhw, int radius_px);

// 3. Mirror/Reflect Pad 1-channel float32 mask (F, H, W) -> (F, pad_h, pad_w) matching RGB pad!
//    Optionally inverts (1 - m) before padding.
mx::array padMaskReflectMetal(
    const mx::array& mask_fhw,
    int pad_h,
    int pad_w,
    int pad_top,
    int pad_left,
    bool invert_mask = false);

// 4. Causal Temporal + 32x32 Spatial MAX-Pool -> STRICTLY BINARY {0.0f, 1.0f} Latent Mask.
//    Input:  mask_padded (F, pad_h, pad_w) float32 with (F-1)%8==0, pad_h%32==0, pad_w%32==0
//    Output: binary_mask_5d (1, 1, 1+(F-1)/8, pad_h/32, pad_w/32) float32 strictly in {0.0f, 1.0f}
mx::array causalBinaryMaxPoolLatentMaskMetal(const mx::array& mask_padded_fhw);

// 5. Fused DiffVAE Unpatchify (4x4, W-before-H) -> Display RGB [0, 1] FP32 (!isfinite-preserving).
mx::array fusedVaeUnpatchifyRgbMetal(const mx::array& raw48_fp32);

// 6. Fused Untiled DiffVAE Unpatchify + Spatial Crop -> Display RGB [0, 1] FP32 (!isfinite-preserving).
mx::array fusedVaeUnpatchifyRgbCropMetal(
    const mx::array& raw48_fp32,
    int crop_top,
    int crop_left,
    int crop_h,
    int crop_w);

// 7. Fused Post-Blend Spatial Crop + Clamp [0, 1] Display RGB FP32 (!isfinite-preserving).
mx::array fusedRgbCropClampMetal(
    const mx::array& rgb_fhw3,
    int crop_top,
    int crop_left,
    int crop_h,
    int crop_w);

// 8. GPU Metal Bilinear Spatial Resize (F, H, W, C) float32 (C in {1, 3, 4}).
mx::array bilinearResizeFramesMetal(
    const mx::array& frames_fhwc,
    int dst_h,
    int dst_w);

// ---------------------------------------------------------------------------
// DiffVAE / VAE Encoder Custom Metal Kernels (MathMode::Safe, Dtype-Polymorphic)
// ---------------------------------------------------------------------------

mx::array na3dMetal(
    const mx::array& q,
    const mx::array& k,
    const mx::array& v,
    int kt,
    int kh,
    int kw);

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

mx::array fusedSwiGluMetal(const mx::array& gate_up);

mx::array fusedPixelNormSilu(const mx::array& x);

std::pair<mx::array, mx::array> fusedStage5CtxNormShift(
    const mx::array& x,
    const mx::array& ctx_proj,
    const mx::array& norm_w_folded,
    const mx::array& shift);

// ---------------------------------------------------------------------------
// Single-Stream Native LTX-2.5 Per-Token Binary Masked DiT Kernels (MathMode::Safe, 64-bit ulong)
// ---------------------------------------------------------------------------

// Selects exact Mode 0 (t=sigma) when binary_mask[row] >= 0.5f, else Mode 1 (t=0.0).
// shift/scale: (2, 4096) bf16, x: (N, 4096) bf16, binary_mask: (N,) fp32 in {0, 1}.
mx::array fusedAdalnRmsNormPerTokenMask(
    const mx::array& x,
    const mx::array& shift,
    const mx::array& scale,
    const mx::array& binary_mask_n_fp32);

// Selects exact Mode 0 gate when binary_mask[row] >= 0.5f, else Mode 1 gate.
mx::array fusedResidualGatePerTokenMask(
    const mx::array& x,
    const mx::array& delta,
    const mx::array& gate,
    const mx::array& binary_mask_n_fp32);

// Single-stream Attn1 fused [Q, K, V, Gate] + bias + QK RMSNorm + 3D RoPE.
// qkvg: (N, 12320) bf16, cos_rope/sin_rope: (N, 32, 64) fp32.
std::tuple<mx::array, mx::array, mx::array, mx::array> fusedDitAttn1QkvgNormRopeSingle(
    const mx::array& qkvg,
    const mx::array& bias,
    const mx::array& q_norm_w,
    const mx::array& k_norm_w,
    const mx::array& cos_rope,
    const mx::array& sin_rope);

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

mx::array fusedDitFinalNormAdalnMetal(
    const mx::array& hidden,
    const mx::array& out_shift,
    const mx::array& out_scale,
    uint32_t n_tokens);

mx::array fusedDitPromptModulateMetal(
    const mx::array& text_bf16,
    const mx::array& vp_shift,
    const mx::array& vp_scale);

// Unified FP32-math Ancestral/Deterministic Euler + Binary Mask Clamp kernel (MathMode::Safe).
// Uses FP64-precomputed step scalars (c_x, c_x0, c_noise). When c_noise == 0.0f, step_noise may be
// a dummy 1-element tensor (zero noise memory allocated on deterministic / final steps!).
// x, v, clean: (N, 128) bf16; binary_mask_n_fp32: (N,) fp32 in {0, 1}; step_noise: (N, 128) fp32 or (1,) fp32.
mx::array fusedEulerAncestralMaskedStepMetal(
    const mx::array& x_bf16,
    const mx::array& vel_bf16,
    const mx::array& clean_bf16,
    const mx::array& binary_mask_n_fp32,
    const mx::array& step_noise_fp32,
    float sigma,
    float c_x,
    float c_x0,
    float c_noise);

// Single-pass SIMD-reduced Adaptive Projected Guidance (APG, MathMode::Safe):
// Decomposes diff = v_cond - v_uncond into parallel (damped by par_weight) + orthogonal (1.0x),
// soft-caps ||diff_apg|| <= norm_cap * ||v_cond||, and returns v_cond + (guidance - 1) * diff_apg.
// v_cond, v_uncond: (N, 128) bf16 -> (N, 128) bf16.
mx::array fusedApgGuidedVelocityMetal(
    const mx::array& v_cond_bf16,
    const mx::array& v_uncond_bf16,
    float guidance_scale,
    float par_weight = 0.25f,
    float norm_cap = 2.2f);

}  // namespace ltxfx
