#pragma once

#include <mlx/mlx.h>

#include <tuple>

namespace ltxag {

namespace mx = mlx::core;

// 1. Custom Metal 3D Shift-Clamped Neighborhood Attention (HD=64).
//    Inputs Q, K, V: (B, NH, T, H, W, 64) bfloat16 (row-contiguous).
//    Output:         (B, T, H, W, NH, 64) bfloat16 (directly transposed for proj!).
mx::array na3dMetal(
    const mx::array& q,
    const mx::array& k,
    const mx::array& v,
    int kt,
    int kh,
    int kw);

// 2. Fused Diffusion VAE Decoder QKV Bias + QK RMSNorm (64) + Q Scale (0.125) + 3D GPT-J RoPE + Transpose.
//    Input qkv_raw: (B, T, H, W, 3*C) bfloat16 (unbiased QKV matmul output).
//    Returns {Q, K, V} each of shape (B, NH, T, H, W, 64) bfloat16.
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

// 3. Single-pass register-cached DiT Pre-Norm + 2-Mode AdaLN Modulation.
//    x: (N, 4096) bf16, shift: (2, 4096) bf16, scale: (2, 4096) bf16.
//    Rows [0, n_target) use mode 0; rows [n_target, N) use mode 1.
mx::array fusedAdalnRmsNorm2Mode(
    const mx::array& x,
    const mx::array& shift,
    const mx::array& scale,
    uint32_t n_target);

// 4. DiT Post-Sublayer 2-Mode Gated Residual Add:
//    out[r, c] = x[r, c] + delta[r, c] * gate[r >= n_target, c]
mx::array fusedResidualGate2Mode(
    const mx::array& x,
    const mx::array& delta,
    const mx::array& gate,
    uint32_t n_target);

// 5a. DiT attn1 fused QKV+Gate bias + full-4096 Q/K RMSNorm + Split-Half RoPE + SDPA transpose.
//     qkvg_raw: (N, 12320) bf16, bias: (12320) bf16, cos/sin: (N_target, 32, 64) fp32.
//     Returns {Q (1,32,N,128), K (1,32,N,128), V (1,32,N,128), gate_logits (N,32)} bf16.
std::tuple<mx::array, mx::array, mx::array, mx::array> fusedDitAttn1QkvgNormRope(
    const mx::array& qkvg_raw,
    const mx::array& qkvg_bias,
    const mx::array& q_norm_w,
    const mx::array& k_norm_w,
    const mx::array& cos_tok,
    const mx::array& sin_tok,
    uint32_t n_target);

// 5b. DiT attn2 fused Q+Gate bias + full-4096 Q RMSNorm + SDPA transpose (no RoPE).
//     qg_raw: (N, 4128) bf16, bias: (4128) bf16.
//     Returns {Q (1,32,N,128), gate_logits (N,32)} bf16.
std::pair<mx::array, mx::array> fusedDitAttn2QgNorm(
    const mx::array& qg_raw,
    const mx::array& qg_bias,
    const mx::array& q_norm_w);

// 5c. DiT attn2 fused KV bias + full-4096 K RMSNorm + SDPA transpose (no RoPE).
//     kv_raw: (Nt, 8192) bf16, bias: (8192) bf16.
//     Returns {K (1,32,Nt,128), V (1,32,Nt,128)} bf16.
std::pair<mx::array, mx::array> fusedDitAttn2KvNorm(
    const mx::array& kv_raw,
    const mx::array& kv_bias,
    const mx::array& k_norm_w);

// 6. DiT Attention Output Per-Head Gate (2*sigmoid) + Layout Un-Transpose.
//    sdpa_out: (1, 32, N, 128) bf16, gate_logits: (N, 32) bf16 -> (N, 4096) bf16.
mx::array fusedSdpaGateTranspose(
    const mx::array& sdpa_out,
    const mx::array& gate_logits);

// 7. VAE Encoder Fused PixelNorm (eps=1e-8) + SiLU.
//    x: (1, T, H, W, C) bf16 where C in {128, 256, 512, 1024} (multiple of 128).
mx::array fusedPixelNormSilu(const mx::array& x);

// 8a. DiffVAE Stage-5 Fused Context Residual Add + Folded RMSNorm + Shift.
//     x: (1, T, H, W, 256) bf16, ctx_proj: (1, T, H, W, 256) bf16.
//     Returns {x_new, h_mod} each (1, T, H, W, 256) bf16.
std::pair<mx::array, mx::array> fusedStage5CtxNormShift(
    const mx::array& x,
    const mx::array& ctx_proj,
    const mx::array& norm1_w_folded,
    const mx::array& shift_msa);

// 8b. DiffVAE Exact Unpatchify (4x4, W-before-H) + Clip([-1,1]->[0,1]) + RGB Mean.
//     raw: (1, F, H4, W4, 48) bf16 -> matte: (F, H4*4, W4*4) fp32.
mx::array fusedVaeUnpatchifyClipMean(const mx::array& raw);

}  // namespace ltxag
