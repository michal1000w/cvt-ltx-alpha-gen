#pragma once

#include <mlx/mlx.h>

#include <cstdint>
#include <tuple>
#include <utility>
#include <vector>

#include "ltxvfx/types.h"

namespace ltxvfx {

namespace mx = mlx::core;

// ---------------------------------------------------------------------------
// Ultra-Fast VFX Pixel-Space & Clean-Plate Metal Kernels (MathMode::Safe, 64-bit ulong)
// ---------------------------------------------------------------------------

// 1. Fused RGB [0, 1] -> [-1, 1] + Centered Mirror/Reflect Pad + Optional Grayscale (Colorization).
//    Input:  rgb_fhw3 (F, H, W, 3) float32
//    Output: vae_in (1, F, pad_h, pad_w, 3) out_dtype (bfloat16 in AutoMixed, float32 in ExactFp32)
//    Sanitizes NaN/Inf, clamps display range [0, 1] -> [-1, 1].
mx::array fusedRgbReflectPadMetal(
    const mx::array& rgb_fhw3,
    int pad_h,
    int pad_w,
    int pad_top,
    int pad_left,
    bool force_grayscale,
    mx::Dtype out_dtype = mx::bfloat16);

// 2. Separable 1D Horizontal / Vertical Binary+Soft Mask Dilation on GPU (64-bit safe).
//    Input:  mask (F, H, W) float32 in [0, 1]
//    Output: dilated_mask (F, H, W) float32 in [0, 1]
mx::array dilateMaskSeparableMetal(const mx::array& mask_fhw, int radius_px);

// 3. Clean-Plate Temporal-Batched Pull-Push Mipmap Surround-Scene Fill + Consistent Mirror Pad.
//    Takes unpadded RGB (F, H, W, 3) fp32 and rough hint mask (F, H, W) fp32 [0, 1]:
//      - Processes in temporal batches (8-16 frames) so 4K/8K prep stays < 2 GB peak!
//      - Fast-bypasses when mask == 0 everywhere (returns standard mirror-padded RGB + zero mask).
//      - Guards w_sum < 1e-6 (all-masked frame falls back to frame mean / neutral 0.5, zero NaN).
//      - Uses log2(max(H, W)) pull-push mipmap pyramid so even >200px silhouettes fill cleanly
//        from surrounding unmasked scene pixels with zero black-box artifacts.
//    Returns:
//      - guide_vae_in: (1, F, pad_h, pad_w, 3) out_dtype in [-1, 1] (surround-filled + mirror-padded)
//      - mask_padded:  (F, pad_h, pad_w) float32 in [0, 1] (dilated + exact same mirror pad)
//      - mask_active:  true if any pixel across clip had dilated mask > 0.01
std::tuple<mx::array, mx::array, bool> cleanPlatePrepGpu(
    const mx::array& rgb_fhw3,
    const mx::array& raw_mask_fhw,
    int pad_h,
    int pad_w,
    int pad_top,
    int pad_left,
    int expand_px,
    mx::Dtype out_dtype = mx::bfloat16);

// 4. Causal Temporal + 32x32 Spatial MAX-Pool Latent Mask Downsampler (LTX-2.5 exact geometry).
//    Input:  mask_padded (F, pad_h, pad_w) float32 with (F-1)%8==0, pad_h%32==0, pad_w%32==0
//    Output: mask_latent (1, 1, 1+(F-1)/8, pad_h/32, pad_w/32) float32 in [0, 1]
//    Causal temporal rule: lt=0 <- f=0; lt=t <- max(f[1+8*(t-1)..8*t]).
//    Spatial rule: 32x32 MAX-pool (with optional 1-cell 0.5 soft halo outside core so seams blend smoothly).
mx::array causalMaxPoolLatentMaskMetal(
    const mx::array& mask_padded_fhw,
    bool add_soft_halo = true);

// 5. Same-Noise Rectified-Flow RePaint Latent Background Blend (Clean-Plate).
//    z_bg(sigma_next) = (1 - sigma_next) * z_bg + sigma_next * eps_0
//    out = m_lat * x_pred + (1 - m_lat) * z_bg(sigma_next)
//    All inputs (1, 128, LF, LH, LW) bf16 except m_lat (1, 1, LF, LH, LW) fp32.
mx::array fusedRePaintLatentBlendMetal(
    const mx::array& x_pred,
    const mx::array& z_bg,
    const mx::array& eps_0,
    const mx::array& m_lat,
    float sigma_next);

// 6. Fused DiffVAE Unpatchify (4x4, W-before-H) -> Display RGB [0, 1] FP32 (!isfinite-preserving).
mx::array fusedVaeUnpatchifyRgbMetal(const mx::array& raw48_fp32);

// 7. Fused Untiled DiffVAE Unpatchify + Spatial Crop -> Display RGB [0, 1] FP32 (!isfinite-preserving).
mx::array fusedVaeUnpatchifyRgbCropMetal(
    const mx::array& raw48_fp32,
    int crop_top,
    int crop_left,
    int crop_h,
    int crop_w);

// 8. Fused Post-Blend Spatial Crop + Clamp [0, 1] Display RGB FP32 (!isfinite-preserving).
mx::array fusedRgbCropClampMetal(
    const mx::array& rgb_fhw3,
    int crop_top,
    int crop_left,
    int crop_h,
    int crop_w);

// 8b. GPU Metal Bilinear Spatial Resize for WorkingScale (F, H, W, C) float32 (C in {3, 4}).
mx::array bilinearResizeFramesMetal(
    const mx::array& frames_fhwc,
    int dst_h,
    int dst_w);

// 9. Zero-Copy 64-Bit Custom Metal Batched-LoRA Slice Add (supports 1..4 slices, arbitrary row count M).
//    Replaces ~29 GB/step mx::slice + mx::concatenate copy storm in Unfused Q8 DiT!
//    base_out: (M, out_total) bf16 (row-contiguous)
//    deltas:   1..4 arrays of shape (M, d_k) bf16 placed at column offsets off_k
//    Output:   (M, out_total) bf16 with base_out[:, off_k:off_k+d_k] += deltas[k]
mx::array fusedAddBatchedLoraMetal(
    const mx::array& base_out,
    const std::vector<mx::array>& deltas,
    const std::vector<int>& col_offsets);

// ---------------------------------------------------------------------------
// DiffVAE / VAE Encoder Custom Metal Kernels (Dtype-Polymorphic: BF16 / FP16 / FP32)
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

// Supports both N_ref == N_target (same RoPE table) and N_ref != N_target (separate cos_ref/sin_ref
// when IC-LoRA metadata specifies reference_downscale_factor > 1).
std::tuple<mx::array, mx::array, mx::array, mx::array> fusedDitAttn1QkvgNormRope(
    const mx::array& qkvg,
    const mx::array& bias,
    const mx::array& q_norm_w,
    const mx::array& k_norm_w,
    const mx::array& cos_tgt,
    const mx::array& sin_tgt,
    const mx::array& cos_ref,
    const mx::array& sin_ref,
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

mx::array fusedDitFinalNormAdalnMetal(
    const mx::array& hidden,
    const mx::array& out_shift,
    const mx::array& out_scale,
    uint32_t n_target);

mx::array fusedDitPromptModulateMetal(
    const mx::array& text_bf16,
    const mx::array& vp_shift,
    const mx::array& vp_scale);

}  // namespace ltxvfx
