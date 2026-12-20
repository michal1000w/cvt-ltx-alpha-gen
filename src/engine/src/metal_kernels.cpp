#include "ltxag/metal_kernels.h"

#include <algorithm>
#include <stdexcept>

namespace ltxag {

namespace {

using KernelFn = mx::fast::CustomKernelFunction;

// ---------------------------------------------------------------------------
// 1. Custom Metal 3D Shift-Clamped Neighborhood Attention (HD=64, 16t/q, unroll4)
//    Reads Q, K, V in (B, NH, T, H, W, 64) bf16.
//    Writes Out DIRECTLY in (B, T, H, W, NH, 64) bf16 (zero post-transpose!).
//    64-bit ulong index math everywhere; divergence-free 16-lane butterfly XOR.
// ---------------------------------------------------------------------------
const KernelFn& getNa3dKernel() {
  static const KernelFn kern = mx::fast::metal_kernel(
      "ltxag_na3d_t16_u4_direct",
      {"Q", "K", "V", "params"},
      {"Out"},
      R"METAL(
    constexpr float LOG2E = 1.4426950408889634f;
    ulong tid = (ulong)thread_position_in_grid.y * (ulong)threads_per_grid.x + (ulong)thread_position_in_grid.x;
    uint sub = (uint)(tid & 15ul);      // 0..15 -> owns 4 dims: sub*4 .. sub*4+3
    ulong q_idx = tid >> 4ul;

    uint T  = params[0];
    uint H  = params[1];
    uint W  = params[2];
    uint NH = params[3];
    uint KT = params[4];
    uint KH = params[5];
    uint KW = params[6];
    uint B  = params[7];

    ulong total_q = (ulong)B * NH * T * H * W;
    // Clamp out-of-bounds tail queries so all 16 lanes in the half-warp stay active for simd_shuffle_xor.
    bool valid = (q_idx < total_q);
    ulong safe_q = valid ? q_idx : 0ul;

    uint w = (uint)(safe_q % W);
    ulong tmp = safe_q / W;
    uint h = (uint)(tmp % H);
    tmp /= H;
    uint t = (uint)(tmp % T);
    tmp /= T;
    uint nh = (uint)(tmp % NH);
    uint b  = (uint)(tmp / NH);

    ulong bnh = (ulong)b * NH + nh;
    ulong vol = (ulong)T * H * W;
    ulong base_bh = bnh * vol;
    ulong q_off = (base_bh + ((ulong)t * H + h) * W + w) * 64ul + (ulong)sub * 4ul;

    float q0 = float(Q[q_off + 0ul]) * LOG2E;
    float q1 = float(Q[q_off + 1ul]) * LOG2E;
    float q2 = float(Q[q_off + 2ul]) * LOG2E;
    float q3 = float(Q[q_off + 3ul]) * LOG2E;

    int st = max(0, min((int)t - (int)(KT >> 1u), (int)T - (int)KT));
    int sh = max(0, min((int)h - (int)(KH >> 1u), (int)H - (int)KH));
    int sw = max(0, min((int)w - (int)(KW >> 1u), (int)W - (int)KW));

    // Finite sentinel (-1e30f) instead of -INFINITY for strict well-defined behavior under MathMode::Fast.
    float m_val = -1e30f;
    float l_val = 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    ulong hw_stride = (ulong)H * W;
    uint kw4 = KW & ~3u;

    for (uint dt = 0; dt < KT; ++dt) {
        ulong kt_base = base_bh + (ulong)(st + (int)dt) * hw_stride;
        for (uint dh = 0; dh < KH; ++dh) {
            ulong kh_base = kt_base + (ulong)(sh + (int)dh) * W + (ulong)sw;
            uint dw = 0;
            for (; dw < kw4; dw += 4u) {
                ulong o0 = (kh_base + dw) * 64ul + (ulong)sub * 4ul;
                ulong o1 = o0 + 64ul;
                ulong o2 = o0 + 128ul;
                ulong o3 = o0 + 192ul;

                float s0 = fma(q0, float(K[o0+0ul]), fma(q1, float(K[o0+1ul]), fma(q2, float(K[o0+2ul]), q3 * float(K[o0+3ul]))));
                float s1 = fma(q0, float(K[o1+0ul]), fma(q1, float(K[o1+1ul]), fma(q2, float(K[o1+2ul]), q3 * float(K[o1+3ul]))));
                float s2 = fma(q0, float(K[o2+0ul]), fma(q1, float(K[o2+1ul]), fma(q2, float(K[o2+2ul]), q3 * float(K[o2+3ul]))));
                float s3 = fma(q0, float(K[o3+0ul]), fma(q1, float(K[o3+1ul]), fma(q2, float(K[o3+2ul]), q3 * float(K[o3+3ul]))));

                s0 += simd_shuffle_xor(s0, 8u); s0 += simd_shuffle_xor(s0, 4u); s0 += simd_shuffle_xor(s0, 2u); s0 += simd_shuffle_xor(s0, 1u);
                s1 += simd_shuffle_xor(s1, 8u); s1 += simd_shuffle_xor(s1, 4u); s1 += simd_shuffle_xor(s1, 2u); s1 += simd_shuffle_xor(s1, 1u);
                s2 += simd_shuffle_xor(s2, 8u); s2 += simd_shuffle_xor(s2, 4u); s2 += simd_shuffle_xor(s2, 2u); s2 += simd_shuffle_xor(s2, 1u);
                s3 += simd_shuffle_xor(s3, 8u); s3 += simd_shuffle_xor(s3, 4u); s3 += simd_shuffle_xor(s3, 2u); s3 += simd_shuffle_xor(s3, 1u);

                float m_new = max(m_val, max(max(s0, s1), max(s2, s3)));
                float alpha = fast::exp2(m_val - m_new);
                float p0 = fast::exp2(s0 - m_new);
                float p1 = fast::exp2(s1 - m_new);
                float p2 = fast::exp2(s2 - m_new);
                float p3 = fast::exp2(s3 - m_new);

                l_val = fma(l_val, alpha, (p0 + p1) + (p2 + p3));
                a0 = fma(a0, alpha, fma(p0, float(V[o0+0ul]), fma(p1, float(V[o1+0ul]), fma(p2, float(V[o2+0ul]), p3 * float(V[o3+0ul])))));
                a1 = fma(a1, alpha, fma(p0, float(V[o0+1ul]), fma(p1, float(V[o1+1ul]), fma(p2, float(V[o2+1ul]), p3 * float(V[o3+1ul])))));
                a2 = fma(a2, alpha, fma(p0, float(V[o0+2ul]), fma(p1, float(V[o1+2ul]), fma(p2, float(V[o2+2ul]), p3 * float(V[o3+2ul])))));
                a3 = fma(a3, alpha, fma(p0, float(V[o0+3ul]), fma(p1, float(V[o1+3ul]), fma(p2, float(V[o2+3ul]), p3 * float(V[o3+3ul])))));
                m_val = m_new;
            }
            for (; dw < KW; ++dw) {
                ulong o0 = (kh_base + dw) * 64ul + (ulong)sub * 4ul;
                float s0 = fma(q0, float(K[o0+0ul]), fma(q1, float(K[o0+1ul]), fma(q2, float(K[o0+2ul]), q3 * float(K[o0+3ul]))));
                s0 += simd_shuffle_xor(s0, 8u); s0 += simd_shuffle_xor(s0, 4u); s0 += simd_shuffle_xor(s0, 2u); s0 += simd_shuffle_xor(s0, 1u);
                float m_new = max(m_val, s0);
                float alpha = fast::exp2(m_val - m_new);
                float p0 = fast::exp2(s0 - m_new);
                l_val = fma(l_val, alpha, p0);
                a0 = fma(a0, alpha, p0 * float(V[o0+0ul]));
                a1 = fma(a1, alpha, p0 * float(V[o0+1ul]));
                a2 = fma(a2, alpha, p0 * float(V[o0+2ul]));
                a3 = fma(a3, alpha, p0 * float(V[o0+3ul]));
                m_val = m_new;
            }
        }
    }

    if (valid) {
        float inv_l = 1.0f / max(l_val, 1e-12f);
        // Write directly into (B, T, H, W, NH, 64) layout!
        ulong out_off = (((((ulong)b * T + t) * H + h) * W + w) * NH + nh) * 64ul + (ulong)sub * 4ul;
        Out[out_off + 0ul] = bfloat(a0 * inv_l);
        Out[out_off + 1ul] = bfloat(a1 * inv_l);
        Out[out_off + 2ul] = bfloat(a2 * inv_l);
        Out[out_off + 3ul] = bfloat(a3 * inv_l);
    }
)METAL",
      "",
      true,
      false,
      mx::fast::CompileOptions(static_cast<int>(mx::fast::MathMode::Fast)));
  return kern;
}

// ---------------------------------------------------------------------------
// 2. Fused DiffVAE QKV Bias + QK RMSNorm (64) + Q Scale (0.125) + 3D GPT-J RoPE + Transpose
//    1 SIMD group (32 threads) per (b, t, h, w, nh). Each lane owns 1 adjacent pair (2*lane, 2*lane+1).
// ---------------------------------------------------------------------------
const KernelFn& getVaeQkvNormRopeKernel() {
  static const KernelFn kern = mx::fast::metal_kernel(
      "ltxag_vae_qkv_norm_rope3d",
      {"qkv", "bias", "qw", "kw", "cos_t", "sin_t", "cos_h", "sin_h", "cos_w", "sin_w", "params"},
      {"Q", "K", "V"},
      R"METAL(
    uint lane = thread_position_in_threadgroup.x & 31u;
    uint sg_in_tg = thread_position_in_threadgroup.x >> 5u;
    uint sgs_per_tg = threads_per_threadgroup.x >> 5u;
    ulong tg_linear = (ulong)threadgroup_position_in_grid.y * (ulong)threadgroups_per_grid.x +
                      (ulong)threadgroup_position_in_grid.x;
    ulong head_idx = tg_linear * sgs_per_tg + sg_in_tg;

    uint B  = params[0];
    uint T  = params[1];
    uint H  = params[2];
    uint W  = params[3];
    uint NH = params[4];
    ulong total_heads = (ulong)B * T * H * W * NH;
    bool valid = (head_idx < total_heads);
    ulong safe_idx = valid ? head_idx : 0ul;

    uint nh = (uint)(safe_idx % NH);
    ulong tmp = safe_idx / NH;
    uint w = (uint)(tmp % W);
    tmp /= W;
    uint h = (uint)(tmp % H);
    tmp /= H;
    uint t = (uint)(tmp % T);
    uint b = (uint)(tmp / T);

    uint C = NH * 64u;
    ulong pix_idx = (((ulong)b * T + t) * H + h) * W + w;
    ulong base_in = pix_idx * (ulong)(3u * C);
    uint c_off = nh * 64u + lane * 2u;

    float q0 = float(qkv[base_in + c_off])           + float(bias[c_off]);
    float q1 = float(qkv[base_in + c_off + 1u])      + float(bias[c_off + 1u]);
    float k0 = float(qkv[base_in + C + c_off])       + float(bias[C + c_off]);
    float k1 = float(qkv[base_in + C + c_off + 1u])  + float(bias[C + c_off + 1u]);
    float v0 = float(qkv[base_in + 2u * C + c_off])  + float(bias[2u * C + c_off]);
    float v1 = float(qkv[base_in + 2u * C + c_off + 1u]) + float(bias[2u * C + c_off + 1u]);

    // Per-head 64-dim RMSNorm (eps = 1e-6)
    float q_ss = simd_sum(q0 * q0 + q1 * q1);
    float k_ss = simd_sum(k0 * k0 + k1 * k1);
    float q_inv = rsqrt(q_ss * (1.0f / 64.0f) + 1e-6f);
    float k_inv = rsqrt(k_ss * (1.0f / 64.0f) + 1e-6f);

    float qw0 = float(qw[lane * 2u]), qw1 = float(qw[lane * 2u + 1u]);
    float kw0 = float(kw[lane * 2u]), kw1 = float(kw[lane * 2u + 1u]);
    // Fold scale = 64^-0.5 = 0.125 into Q before RoPE, matching upstream combined/attn.py
    q0 = (q0 * q_inv * qw0) * 0.125f;
    q1 = (q1 * q_inv * qw1) * 0.125f;
    k0 =  k0 * k_inv * kw0;
    k1 =  k1 * k_inv * kw1;

    // 3D GPT-J interleaved RoPE: [0..16) -> T (8 pairs), [16..40) -> H (12 pairs), [40..64) -> W (12 pairs)
    float cs, sn;
    if (lane < 8u) {
        ulong off = (ulong)t * 8ul + lane;
        cs = cos_t[off]; sn = sin_t[off];
    } else if (lane < 20u) {
        ulong off = (ulong)h * 12ul + (lane - 8u);
        cs = cos_h[off]; sn = sin_h[off];
    } else {
        ulong off = (ulong)w * 12ul + (lane - 20u);
        cs = cos_w[off]; sn = sin_w[off];
    }

    float rq0 = q0 * cs - q1 * sn;
    float rq1 = q0 * sn + q1 * cs;
    float rk0 = k0 * cs - k1 * sn;
    float rk1 = k0 * sn + k1 * cs;

    if (valid) {
        ulong out_off = (((((ulong)b * NH + nh) * T + t) * H + h) * W + w) * 64ul + (ulong)lane * 2ul;
        Q[out_off]      = bfloat(rq0);
        Q[out_off + 1u] = bfloat(rq1);
        K[out_off]      = bfloat(rk0);
        K[out_off + 1u] = bfloat(rk1);
        V[out_off]      = bfloat(v0);
        V[out_off + 1u] = bfloat(v1);
    }
)METAL");
  return kern;
}

// ---------------------------------------------------------------------------
// 3. Single-Pass Register-Cached DiT Pre-Norm + 2-Mode AdaLN Modulation
//    1 threadgroup (256 threads = 8 SGs) per token row (D = 4096 -> 16 elems/thread).
// ---------------------------------------------------------------------------
const KernelFn& getAdalnRmsNorm2ModeKernel() {
  static const KernelFn kern = mx::fast::metal_kernel(
      "ltxag_adaln_rmsnorm_2mode",
      {"x", "shift", "scale", "params"},
      {"out"},
      R"METAL(
    uint tid = thread_position_in_threadgroup.x; // 0..255
    uint lane = tid & 31u;
    uint sg = tid >> 5u;
    ulong row = (ulong)threadgroup_position_in_grid.x;
    uint N = params[0];
    uint n_target = params[1];
    if (row >= (ulong)N) return;

    ulong base = row * 4096ul + (ulong)tid * 16ul;
    float v[16];
    float local_ss = 0.0f;
    for (uint k = 0; k < 16u; ++k) {
        float val = float(x[base + k]);
        v[k] = val;
        local_ss = fma(val, val, local_ss);
    }
    float sg_ss = simd_sum(local_ss);
    threadgroup float sm[8];
    if (lane == 0u) sm[sg] = sg_ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float tot_ss = 0.0f;
    for (uint i = 0; i < 8u; ++i) tot_ss += sm[i];
    float inv_rms = rsqrt(tot_ss * (1.0f / 4096.0f) + 1e-6f);

    ulong m_off = ((row >= (ulong)n_target) ? 4096ul : 0ul) + (ulong)tid * 16ul;
    for (uint k = 0; k < 16u; ++k) {
        float sc = 1.0f + float(scale[m_off + k]);
        float sh = float(shift[m_off + k]);
        out[base + k] = bfloat(fma(v[k] * inv_rms, sc, sh));
    }
)METAL");
  return kern;
}

// ---------------------------------------------------------------------------
// 4. DiT Post-Sublayer 2-Mode Gated Residual Add (vectorized 4 elems/thread)
// ---------------------------------------------------------------------------
const KernelFn& getResidualGate2ModeKernel() {
  static const KernelFn kern = mx::fast::metal_kernel(
      "ltxag_residual_gate_2mode",
      {"x", "delta", "gate", "params"},
      {"out"},
      R"METAL(
    ulong idx4 = (ulong)thread_position_in_grid.y * (ulong)threads_per_grid.x +
                 (ulong)thread_position_in_grid.x;
    uint N = params[0];
    uint n_target = params[1];
    ulong total4 = (ulong)N * 1024ul; // 4096 / 4 = 1024
    if (idx4 >= total4) return;

    ulong row = idx4 >> 10ul;
    ulong col = (idx4 & 1023ul) << 2ul;
    ulong off = row * 4096ul + col;
    ulong g_off = ((row >= (ulong)n_target) ? 4096ul : 0ul) + col;

    for (uint k = 0; k < 4u; ++k) {
        out[off + k] = bfloat(fma(float(delta[off + k]), float(gate[g_off + k]), float(x[off + k])));
    }
)METAL");
  return kern;
}

// ---------------------------------------------------------------------------
// 5a. DiT attn1 Fused QKV+Gate Bias + Full-4096 Q/K RMSNorm + Split-Half RoPE + Transpose
//     1 threadgroup (256 threads) per token r.
//     tid -> h = tid >> 3 (0..31), d_base = (tid & 7) << 3 (0,8,...,56).
//     Each thread holds 8 lower-half + 8 upper-half elements of Q, K, V!
// ---------------------------------------------------------------------------
const KernelFn& getDitAttn1QkvgNormRopeKernel() {
  static const KernelFn kern = mx::fast::metal_kernel(
      "ltxag_dit_attn1_qkvg_norm_rope",
      {"qkvg", "bias", "qw", "kw", "cos_tok", "sin_tok", "params"},
      {"Q", "K", "V", "gate_logits"},
      R"METAL(
    uint tid = thread_position_in_threadgroup.x; // 0..255
    uint lane = tid & 31u;
    uint sg = tid >> 5u;
    ulong row = (ulong)threadgroup_position_in_grid.x;
    uint N = params[0];
    uint n_target = params[1];
    if (row >= (ulong)N) return;

    uint h = tid >> 3u;            // 0..31
    uint d_base = (tid & 7u) << 3u; // 0, 8, ..., 56
    uint c_lo = h * 128u + d_base;
    uint c_hi = c_lo + 64u;
    ulong in_base = row * 12320ul;

    float ql[8], qh[8], kl[8], kh[8];
    float q_ss = 0.0f, k_ss = 0.0f;
    for (uint i = 0; i < 8u; ++i) {
        float a = float(qkvg[in_base + c_lo + i]) + float(bias[c_lo + i]);
        float b = float(qkvg[in_base + c_hi + i]) + float(bias[c_hi + i]);
        ql[i] = a; qh[i] = b;
        q_ss = fma(a, a, fma(b, b, q_ss));

        float c = float(qkvg[in_base + 4096ul + c_lo + i]) + float(bias[4096u + c_lo + i]);
        float d = float(qkvg[in_base + 4096ul + c_hi + i]) + float(bias[4096u + c_hi + i]);
        kl[i] = c; kh[i] = d;
        k_ss = fma(c, c, fma(d, d, k_ss));
    }

    float q_sg = simd_sum(q_ss);
    float k_sg = simd_sum(k_ss);
    threadgroup float sm_q[8], sm_k[8];
    if (lane == 0u) {
        sm_q[sg] = q_sg;
        sm_k[sg] = k_sg;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float q_tot = 0.0f, k_tot = 0.0f;
    for (uint i = 0; i < 8u; ++i) {
        q_tot += sm_q[i];
        k_tot += sm_k[i];
    }
    float q_inv = rsqrt(q_tot * (1.0f / 4096.0f) + 1e-6f);
    float k_inv = rsqrt(k_tot * (1.0f / 4096.0f) + 1e-6f);

    // Token-major coalesced RoPE lookup: cos_tok / sin_tok shape (N_target, 32, 64) fp32
    ulong tok_pos = row % (ulong)n_target;
    ulong rope_base = (tok_pos * 32ul + h) * 64ul + d_base;
    ulong out_head_row = ((ulong)h * N + row) * 128ul;

    for (uint i = 0; i < 8u; ++i) {
        float cs = cos_tok[rope_base + i];
        float sn = sin_tok[rope_base + i];

        float nql = ql[i] * q_inv * float(qw[c_lo + i]);
        float nqh = qh[i] * q_inv * float(qw[c_hi + i]);
        Q[out_head_row + d_base + i]       = bfloat(nql * cs - nqh * sn);
        Q[out_head_row + d_base + 64u + i] = bfloat(nql * sn + nqh * cs);

        float nkl = kl[i] * k_inv * float(kw[c_lo + i]);
        float nkh = kh[i] * k_inv * float(kw[c_hi + i]);
        K[out_head_row + d_base + i]       = bfloat(nkl * cs - nkh * sn);
        K[out_head_row + d_base + 64u + i] = bfloat(nkl * sn + nkh * cs);

        float vl = float(qkvg[in_base + 8192ul + c_lo + i]) + float(bias[8192u + c_lo + i]);
        float vh = float(qkvg[in_base + 8192ul + c_hi + i]) + float(bias[8192u + c_hi + i]);
        V[out_head_row + d_base + i]       = bfloat(vl);
        V[out_head_row + d_base + 64u + i] = bfloat(vh);
    }

    if (tid < 32u) {
        gate_logits[row * 32ul + tid] = bfloat(float(qkvg[in_base + 12288ul + tid]) + float(bias[12288u + tid]));
    }
)METAL");
  return kern;
}

// ---------------------------------------------------------------------------
// 5b. DiT attn2 Fused Q+Gate Bias + Full-4096 Q RMSNorm + SDPA Transpose
// ---------------------------------------------------------------------------
const KernelFn& getDitAttn2QgNormKernel() {
  static const KernelFn kern = mx::fast::metal_kernel(
      "ltxag_dit_attn2_qg_norm",
      {"qg", "bias", "qw", "params"},
      {"Q", "gate_logits"},
      R"METAL(
    uint tid = thread_position_in_threadgroup.x; // 0..255
    uint lane = tid & 31u;
    uint sg = tid >> 5u;
    ulong row = (ulong)threadgroup_position_in_grid.x;
    uint N = params[0];
    if (row >= (ulong)N) return;

    uint h = tid >> 3u;
    uint d_base = (tid & 7u) << 3u;
    uint c_lo = h * 128u + d_base;
    uint c_hi = c_lo + 64u;
    ulong in_base = row * 4128ul;

    float ql[8], qh[8];
    float q_ss = 0.0f;
    for (uint i = 0; i < 8u; ++i) {
        float a = float(qg[in_base + c_lo + i]) + float(bias[c_lo + i]);
        float b = float(qg[in_base + c_hi + i]) + float(bias[c_hi + i]);
        ql[i] = a; qh[i] = b;
        q_ss = fma(a, a, fma(b, b, q_ss));
    }
    float q_sg = simd_sum(q_ss);
    threadgroup float sm[8];
    if (lane == 0u) sm[sg] = q_sg;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float q_tot = 0.0f;
    for (uint i = 0; i < 8u; ++i) q_tot += sm[i];
    float q_inv = rsqrt(q_tot * (1.0f / 4096.0f) + 1e-6f);

    ulong out_head_row = ((ulong)h * N + row) * 128ul;
    for (uint i = 0; i < 8u; ++i) {
        Q[out_head_row + d_base + i]       = bfloat(ql[i] * q_inv * float(qw[c_lo + i]));
        Q[out_head_row + d_base + 64u + i] = bfloat(qh[i] * q_inv * float(qw[c_hi + i]));
    }
    if (tid < 32u) {
        gate_logits[row * 32ul + tid] = bfloat(float(qg[in_base + 4096ul + tid]) + float(bias[4096u + tid]));
    }
)METAL");
  return kern;
}

// ---------------------------------------------------------------------------
// 5c. DiT attn2 Fused KV Bias + Full-4096 K RMSNorm + SDPA Transpose
// ---------------------------------------------------------------------------
const KernelFn& getDitAttn2KvNormKernel() {
  static const KernelFn kern = mx::fast::metal_kernel(
      "ltxag_dit_attn2_kv_norm",
      {"kv", "bias", "kw", "params"},
      {"K", "V"},
      R"METAL(
    uint tid = thread_position_in_threadgroup.x; // 0..255
    uint lane = tid & 31u;
    uint sg = tid >> 5u;
    ulong row = (ulong)threadgroup_position_in_grid.x;
    uint Nt = params[0];
    if (row >= (ulong)Nt) return;

    uint h = tid >> 3u;
    uint d_base = (tid & 7u) << 3u;
    uint c_lo = h * 128u + d_base;
    uint c_hi = c_lo + 64u;
    ulong in_base = row * 8192ul;

    float kl[8], kh[8];
    float k_ss = 0.0f;
    for (uint i = 0; i < 8u; ++i) {
        float a = float(kv[in_base + c_lo + i]) + float(bias[c_lo + i]);
        float b = float(kv[in_base + c_hi + i]) + float(bias[c_hi + i]);
        kl[i] = a; kh[i] = b;
        k_ss = fma(a, a, fma(b, b, k_ss));
    }
    float k_sg = simd_sum(k_ss);
    threadgroup float sm[8];
    if (lane == 0u) sm[sg] = k_sg;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float k_tot = 0.0f;
    for (uint i = 0; i < 8u; ++i) k_tot += sm[i];
    float k_inv = rsqrt(k_tot * (1.0f / 4096.0f) + 1e-6f);

    ulong out_head_row = ((ulong)h * Nt + row) * 128ul;
    for (uint i = 0; i < 8u; ++i) {
        K[out_head_row + d_base + i]       = bfloat(kl[i] * k_inv * float(kw[c_lo + i]));
        K[out_head_row + d_base + 64u + i] = bfloat(kh[i] * k_inv * float(kw[c_hi + i]));
        V[out_head_row + d_base + i]       = bfloat(float(kv[in_base + 4096ul + c_lo + i]) + float(bias[4096u + c_lo + i]));
        V[out_head_row + d_base + 64u + i] = bfloat(float(kv[in_base + 4096ul + c_hi + i]) + float(bias[4096u + c_hi + i]));
    }
)METAL");
  return kern;
}

// ---------------------------------------------------------------------------
// 6. DiT Attention Output Per-Head Gate (2*sigmoid) + Layout Un-Transpose
// ---------------------------------------------------------------------------
const KernelFn& getSdpaGateTransposeKernel() {
  static const KernelFn kern = mx::fast::metal_kernel(
      "ltxag_sdpa_gate_transpose",
      {"sdpa_out", "gate_logits", "params"},
      {"out"},
      R"METAL(
    ulong idx4 = (ulong)thread_position_in_grid.y * (ulong)threads_per_grid.x +
                 (ulong)thread_position_in_grid.x;
    uint N = params[0];
    ulong total4 = (ulong)N * 1024ul; // 4096 / 4
    if (idx4 >= total4) return;

    ulong row = idx4 >> 10ul;
    uint col = (uint)((idx4 & 1023ul) << 2ul);
    uint h = col >> 7u;      // col / 128
    uint d = col & 127u;     // col % 128

    float gl = float(gate_logits[row * 32ul + h]);
    float g = 2.0f / (1.0f + exp(-gl));

    ulong in_off = ((ulong)h * N + row) * 128ul + d;
    ulong out_off = row * 4096ul + col;
    for (uint k = 0; k < 4u; ++k) {
        out[out_off + k] = bfloat(float(sdpa_out[in_off + k]) * g);
    }
)METAL");
  return kern;
}

// ---------------------------------------------------------------------------
// 7. VAE Encoder Fused PixelNorm (eps=1e-8) + SiLU
//    1 SIMD group (32 threads) per pixel, pure simd_sum, 0 barriers.
// ---------------------------------------------------------------------------
const KernelFn& getPixelNormSiluKernel() {
  static const KernelFn kern = mx::fast::metal_kernel(
      "ltxag_pixel_norm_silu",
      {"x", "params"},
      {"out"},
      R"METAL(
    uint lane = thread_position_in_threadgroup.x & 31u;
    uint sg_in_tg = thread_position_in_threadgroup.x >> 5u;
    uint sgs_per_tg = threads_per_threadgroup.x >> 5u;
    ulong tg_linear = (ulong)threadgroup_position_in_grid.y * (ulong)threadgroups_per_grid.x +
                      (ulong)threadgroup_position_in_grid.x;
    ulong pix = tg_linear * sgs_per_tg + sg_in_tg;

    uint num_pix = params[0];
    uint C = params[1];
    bool valid = (pix < (ulong)num_pix);
    ulong safe_pix = valid ? pix : 0ul;
    ulong base = safe_pix * (ulong)C;

    float ss = 0.0f;
    for (uint c = lane; c < C; c += 32u) {
        float v = float(x[base + c]);
        ss = fma(v, v, ss);
    }
    float tot_ss = simd_sum(ss);
    float inv_rms = rsqrt(tot_ss / float(C) + 1e-8f);

    if (valid) {
        for (uint c = lane; c < C; c += 32u) {
            float y = float(x[base + c]) * inv_rms;
            float s = y / (1.0f + exp(-y));
            out[base + c] = bfloat(s);
        }
    }
)METAL");
  return kern;
}

// ---------------------------------------------------------------------------
// 8a. DiffVAE Stage-5 Fused Context Add + Folded RMSNorm + Shift (C=256)
//     1 SIMD group (32 threads) per voxel -> 8 elements/thread in registers, 0 barriers!
// ---------------------------------------------------------------------------
const KernelFn& getStage5CtxNormShiftKernel() {
  static const KernelFn kern = mx::fast::metal_kernel(
      "ltxag_stage5_ctx_norm_shift",
      {"x", "ctx_proj", "norm_w", "shift", "params"},
      {"x_new", "h_mod"},
      R"METAL(
    uint lane = thread_position_in_threadgroup.x & 31u;
    uint sg_in_tg = thread_position_in_threadgroup.x >> 5u;
    uint sgs_per_tg = threads_per_threadgroup.x >> 5u;
    ulong tg_linear = (ulong)threadgroup_position_in_grid.y * (ulong)threadgroups_per_grid.x +
                      (ulong)threadgroup_position_in_grid.x;
    ulong vox = tg_linear * sgs_per_tg + sg_in_tg;

    ulong num_vox = ((ulong)params[1] << 32ul) | (ulong)params[0];
    bool valid = (vox < num_vox);
    ulong safe_vox = valid ? vox : 0ul;
    ulong base = safe_vox * 256ul + (ulong)lane * 8ul;
    uint c0 = lane * 8u;

    float v[8];
    float ss = 0.0f;
    for (uint k = 0; k < 8u; ++k) {
        float sum = float(x[base + k]) + float(ctx_proj[base + k]);
        v[k] = sum;
        ss = fma(sum, sum, ss);
    }
    float tot_ss = simd_sum(ss);
    float inv_rms = rsqrt(tot_ss * (1.0f / 256.0f) + 1e-6f);

    if (valid) {
        for (uint k = 0; k < 8u; ++k) {
            x_new[base + k] = bfloat(v[k]);
            h_mod[base + k] = bfloat(fma(v[k] * inv_rms, float(norm_w[c0 + k]), float(shift[c0 + k])));
        }
    }
)METAL");
  return kern;
}

// ---------------------------------------------------------------------------
// 8b. DiffVAE Exact Unpatchify (4x4, W-before-H) + Clip([-1,1]->[0,1]) + RGB Mean
// ---------------------------------------------------------------------------
const KernelFn& getVaeUnpatchifyClipMeanKernel() {
  static const KernelFn kern = mx::fast::metal_kernel(
      "ltxag_vae_unpatchify_clip_mean",
      {"raw", "params"},
      {"matte"},
      R"METAL(
    ulong idx = (ulong)thread_position_in_grid.y * (ulong)threads_per_grid.x +
                (ulong)thread_position_in_grid.x;
    uint F  = params[0];
    uint H4 = params[1];
    uint W4 = params[2];
    uint H  = H4 * 4u;
    uint W  = W4 * 4u;
    ulong total = (ulong)F * H * W;
    if (idx >= total) return;

    uint x = (uint)(idx % W);
    ulong tmp = idx / W;
    uint y = (uint)(tmp % H);
    uint f = (uint)(tmp / H);

    uint h4 = y >> 2u;
    uint q  = y & 3u;   // h_sub
    uint w4 = x >> 2u;
    uint r  = x & 3u;   // w_sub

    // W-before-H channel packing: c*16 + r*4 + q
    uint sub = r * 4u + q;
    ulong in_base = (((ulong)f * H4 + h4) * W4 + w4) * 48ul;

    // Preserve NaN explicitly so downstream mx::isfinite catches upstream numerical explosions
    // instead of Metal's IEEE-754 minNum/maxNum clamp silently turning NaN into 0.0.
    float r0 = (float(raw[in_base + 0u  + sub]) + 1.0f) * 0.5f;
    float r1 = (float(raw[in_base + 16u + sub]) + 1.0f) * 0.5f;
    float r2 = (float(raw[in_base + 32u + sub]) + 1.0f) * 0.5f;
    float v0 = isnan(r0) ? r0 : clamp(r0, 0.0f, 1.0f);
    float v1 = isnan(r1) ? r1 : clamp(r1, 0.0f, 1.0f);
    float v2 = isnan(r2) ? r2 : clamp(r2, 0.0f, 1.0f);
    matte[idx] = (v0 + v1 + v2) * (1.0f / 3.0f);
)METAL");
  return kern;
}

// Safe 2D Metal dispatch grid helper (never overflows signed 32-bit int grid dims).
std::tuple<int, int, int> makeSafeGrid2d(uint64_t total_threads, int tg_x) {
  if (total_threads == 0 || tg_x <= 0) {
    throw std::invalid_argument("Invalid empty Metal dispatch grid");
  }
  // 16,777,216 is a multiple of every power-of-two tg_x (32, 64, 128, 256) and << INT32_MAX.
  constexpr uint64_t kMaxGridX = 16777216ULL;
  uint64_t tg = static_cast<uint64_t>(tg_x);
  if (total_threads <= kMaxGridX) {
    uint64_t gx = ((total_threads + tg - 1) / tg) * tg;
    return {static_cast<int>(gx), 1, 1};
  }
  uint64_t gy = (total_threads + kMaxGridX - 1) / kMaxGridX;
  if (gy > 2000000000ULL) {
    throw std::runtime_error("Metal 2D dispatch grid exceeds bounds");
  }
  return {static_cast<int>(kMaxGridX), static_cast<int>(gy), 1};
}

}  // namespace

mx::array na3dMetal(
    const mx::array& q,
    const mx::array& k,
    const mx::array& v,
    int kt,
    int kh,
    int kw) {
  if (q.ndim() != 6 || q.shape(5) != 64 || k.shape() != q.shape() || v.shape() != q.shape()) {
    throw std::invalid_argument("na3dMetal expects matching (B, NH, T, H, W, 64) Q/K/V tensors");
  }
  if (kt <= 0 || kh <= 0 || kw <= 0) {
    throw std::invalid_argument("na3dMetal kernel dimensions must be positive");
  }
  // q, k, v: (B, NH, T, H, W, 64)
  int B = q.shape(0);
  int NH = q.shape(1);
  int T = q.shape(2);
  int H = q.shape(3);
  int W = q.shape(4);
  if (B <= 0 || NH <= 0 || T <= 0 || H <= 0 || W <= 0) {
    throw std::invalid_argument("na3dMetal tensor dimensions must be positive");
  }
  int ekt = std::min(kt, T);
  int ekh = std::min(kh, H);
  int ekw = std::min(kw, W);

  uint32_t pdata[8] = {
      static_cast<uint32_t>(T), static_cast<uint32_t>(H), static_cast<uint32_t>(W),
      static_cast<uint32_t>(NH), static_cast<uint32_t>(ekt), static_cast<uint32_t>(ekh),
      static_cast<uint32_t>(ekw), static_cast<uint32_t>(B)};
  mx::array params(pdata, {8}, mx::uint32);

  uint64_t total_threads = static_cast<uint64_t>(B) * NH * T * H * W * 16ULL;
  constexpr int kTg = 128;

  auto outs = getNa3dKernel()(
      {q, k, v, params},
      {{B, T, H, W, NH, 64}},
      {mx::bfloat16},
      makeSafeGrid2d(total_threads, kTg),
      {kTg, 1, 1},
      {},
      std::nullopt,
      false,
      {});
  return outs[0];
}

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
    int num_heads) {
  if (qkv_raw.ndim() != 5 || num_heads <= 0 || qkv_raw.shape(4) != 3 * num_heads * 64) {
    throw std::invalid_argument("fusedVaeQkvNormRope3d expects (B, T, H, W, 3*NH*64)");
  }
  int B = qkv_raw.shape(0);
  int T = qkv_raw.shape(1);
  int H = qkv_raw.shape(2);
  int W = qkv_raw.shape(3);
  if (B <= 0 || T <= 0 || H <= 0 || W <= 0) {
    throw std::invalid_argument("fusedVaeQkvNormRope3d dimensions must be positive");
  }
  uint32_t pdata[5] = {
      static_cast<uint32_t>(B), static_cast<uint32_t>(T), static_cast<uint32_t>(H),
      static_cast<uint32_t>(W), static_cast<uint32_t>(num_heads)};
  mx::array params(pdata, {5}, mx::uint32);

  uint64_t total_heads = static_cast<uint64_t>(B) * T * H * W * num_heads;
  constexpr int kSgsPerTg = 4;
  uint64_t num_tg = (total_heads + kSgsPerTg - 1) / kSgsPerTg;
  constexpr int kTgX = kSgsPerTg * 32;

  mx::Shape out_shape = {B, num_heads, T, H, W, 64};
  auto outs = getVaeQkvNormRopeKernel()(
      {qkv_raw, qkv_bias, q_norm_w, k_norm_w, cos_t, sin_t, cos_h, sin_h, cos_w, sin_w, params},
      {out_shape, out_shape, out_shape},
      {mx::bfloat16, mx::bfloat16, mx::bfloat16},
      makeSafeGrid2d(num_tg * static_cast<uint64_t>(kTgX), kTgX),
      {kTgX, 1, 1},
      {},
      std::nullopt,
      false,
      {});
  return {outs[0], outs[1], outs[2]};
}

mx::array fusedAdalnRmsNorm2Mode(
    const mx::array& x,
    const mx::array& shift,
    const mx::array& scale,
    uint32_t n_target) {
  if (x.ndim() != 2 || x.shape(0) <= 0 || x.shape(1) != 4096) {
    throw std::invalid_argument("fusedAdalnRmsNorm2Mode expects (N, 4096)");
  }
  int N = x.shape(0);
  uint32_t pdata[2] = {static_cast<uint32_t>(N), n_target};
  mx::array params(pdata, {2}, mx::uint32);

  auto outs = getAdalnRmsNorm2ModeKernel()(
      {x, shift, scale, params},
      {{N, 4096}},
      {mx::bfloat16},
      {N * 256, 1, 1},
      {256, 1, 1},
      {},
      std::nullopt,
      false,
      {});
  return outs[0];
}

mx::array fusedResidualGate2Mode(
    const mx::array& x,
    const mx::array& delta,
    const mx::array& gate,
    uint32_t n_target) {
  if (x.ndim() != 2 || x.shape(0) <= 0 || x.shape(1) != 4096) {
    throw std::invalid_argument("fusedResidualGate2Mode expects (N, 4096)");
  }
  int N = x.shape(0);
  uint32_t pdata[2] = {static_cast<uint32_t>(N), n_target};
  mx::array params(pdata, {2}, mx::uint32);

  uint64_t total4 = static_cast<uint64_t>(N) * 1024ULL;
  constexpr int kTg = 256;
  auto outs = getResidualGate2ModeKernel()(
      {x, delta, gate, params},
      {{N, 4096}},
      {mx::bfloat16},
      makeSafeGrid2d(total4, kTg),
      {kTg, 1, 1},
      {},
      std::nullopt,
      false,
      {});
  return outs[0];
}

std::tuple<mx::array, mx::array, mx::array, mx::array> fusedDitAttn1QkvgNormRope(
    const mx::array& qkvg_raw,
    const mx::array& qkvg_bias,
    const mx::array& q_norm_w,
    const mx::array& k_norm_w,
    const mx::array& cos_tok,
    const mx::array& sin_tok,
    uint32_t n_target) {
  if (qkvg_raw.ndim() != 2 || qkvg_raw.shape(0) <= 0 || qkvg_raw.shape(1) != 12320 || n_target == 0) {
    throw std::invalid_argument("fusedDitAttn1QkvgNormRope expects (N, 12320) with n_target > 0");
  }
  int N = qkvg_raw.shape(0);
  uint32_t pdata[2] = {static_cast<uint32_t>(N), n_target};
  mx::array params(pdata, {2}, mx::uint32);

  mx::Shape qkv_shape = {1, 32, N, 128};
  auto outs = getDitAttn1QkvgNormRopeKernel()(
      {qkvg_raw, qkvg_bias, q_norm_w, k_norm_w, cos_tok, sin_tok, params},
      {qkv_shape, qkv_shape, qkv_shape, {N, 32}},
      {mx::bfloat16, mx::bfloat16, mx::bfloat16, mx::bfloat16},
      {N * 256, 1, 1},
      {256, 1, 1},
      {},
      std::nullopt,
      false,
      {});
  return {outs[0], outs[1], outs[2], outs[3]};
}

std::pair<mx::array, mx::array> fusedDitAttn2QgNorm(
    const mx::array& qg_raw,
    const mx::array& qg_bias,
    const mx::array& q_norm_w) {
  if (qg_raw.ndim() != 2 || qg_raw.shape(0) <= 0 || qg_raw.shape(1) != 4128) {
    throw std::invalid_argument("fusedDitAttn2QgNorm expects (N, 4128)");
  }
  int N = qg_raw.shape(0);
  uint32_t pdata[1] = {static_cast<uint32_t>(N)};
  mx::array params(pdata, {1}, mx::uint32);

  auto outs = getDitAttn2QgNormKernel()(
      {qg_raw, qg_bias, q_norm_w, params},
      {{1, 32, N, 128}, {N, 32}},
      {mx::bfloat16, mx::bfloat16},
      {N * 256, 1, 1},
      {256, 1, 1},
      {},
      std::nullopt,
      false,
      {});
  return {outs[0], outs[1]};
}

std::pair<mx::array, mx::array> fusedDitAttn2KvNorm(
    const mx::array& kv_raw,
    const mx::array& kv_bias,
    const mx::array& k_norm_w) {
  if (kv_raw.ndim() != 2 || kv_raw.shape(0) <= 0 || kv_raw.shape(1) != 8192) {
    throw std::invalid_argument("fusedDitAttn2KvNorm expects (Nt, 8192)");
  }
  int Nt = kv_raw.shape(0);
  uint32_t pdata[1] = {static_cast<uint32_t>(Nt)};
  mx::array params(pdata, {1}, mx::uint32);

  mx::Shape s = {1, 32, Nt, 128};
  auto outs = getDitAttn2KvNormKernel()(
      {kv_raw, kv_bias, k_norm_w, params},
      {s, s},
      {mx::bfloat16, mx::bfloat16},
      {Nt * 256, 1, 1},
      {256, 1, 1},
      {},
      std::nullopt,
      false,
      {});
  return {outs[0], outs[1]};
}

mx::array fusedSdpaGateTranspose(
    const mx::array& sdpa_out,
    const mx::array& gate_logits) {
  if (sdpa_out.ndim() != 4 || sdpa_out.shape(1) != 32 || sdpa_out.shape(2) <= 0 || sdpa_out.shape(3) != 128) {
    throw std::invalid_argument("fusedSdpaGateTranspose expects (1, 32, N, 128)");
  }
  int N = sdpa_out.shape(2);
  uint32_t pdata[1] = {static_cast<uint32_t>(N)};
  mx::array params(pdata, {1}, mx::uint32);

  uint64_t total4 = static_cast<uint64_t>(N) * 1024ULL;
  constexpr int kTg = 256;
  auto outs = getSdpaGateTransposeKernel()(
      {sdpa_out, gate_logits, params},
      {{N, 4096}},
      {mx::bfloat16},
      makeSafeGrid2d(total4, kTg),
      {kTg, 1, 1},
      {},
      std::nullopt,
      false,
      {});
  return outs[0];
}

mx::array fusedPixelNormSilu(const mx::array& x) {
  if (x.ndim() != 5 || x.shape(4) <= 0 || (x.shape(4) % 128) != 0) {
    throw std::invalid_argument("fusedPixelNormSilu expects (B, T, H, W, C) with C multiple of 128");
  }
  int B = x.shape(0);
  int T = x.shape(1);
  int H = x.shape(2);
  int W = x.shape(3);
  int C = x.shape(4);
  uint64_t num_pix64 = static_cast<uint64_t>(B) * T * H * W;
  if (num_pix64 == 0 || num_pix64 > 0xFFFFFFFFULL) {
    throw std::invalid_argument("fusedPixelNormSilu pixel count out of bounds");
  }
  uint32_t pdata[2] = {static_cast<uint32_t>(num_pix64), static_cast<uint32_t>(C)};
  mx::array params(pdata, {2}, mx::uint32);

  constexpr int kSgsPerTg = 4;
  uint64_t num_tg = (num_pix64 + kSgsPerTg - 1) / kSgsPerTg;
  constexpr int kTgX = kSgsPerTg * 32;

  auto outs = getPixelNormSiluKernel()(
      {x, params},
      {x.shape()},
      {mx::bfloat16},
      makeSafeGrid2d(num_tg * static_cast<uint64_t>(kTgX), kTgX),
      {kTgX, 1, 1},
      {},
      std::nullopt,
      false,
      {});
  return outs[0];
}

std::pair<mx::array, mx::array> fusedStage5CtxNormShift(
    const mx::array& x,
    const mx::array& ctx_proj,
    const mx::array& norm1_w_folded,
    const mx::array& shift_msa) {
  if (x.ndim() != 5 || x.shape(4) != 256 || x.size() == 0) {
    throw std::invalid_argument("fusedStage5CtxNormShift expects (B, T, H, W, 256)");
  }
  uint64_t num_vox = static_cast<uint64_t>(x.size()) / 256ULL;
  uint32_t pdata[2] = {static_cast<uint32_t>(num_vox & 0xFFFFFFFFULL),
                       static_cast<uint32_t>(num_vox >> 32ULL)};
  mx::array params(pdata, {2}, mx::uint32);

  constexpr int kSgsPerTg = 4;
  uint64_t num_tg = (num_vox + kSgsPerTg - 1) / kSgsPerTg;
  constexpr int kTgX = kSgsPerTg * 32;

  auto outs = getStage5CtxNormShiftKernel()(
      {x, ctx_proj, norm1_w_folded, shift_msa, params},
      {x.shape(), x.shape()},
      {mx::bfloat16, mx::bfloat16},
      makeSafeGrid2d(num_tg * static_cast<uint64_t>(kTgX), kTgX),
      {kTgX, 1, 1},
      {},
      std::nullopt,
      false,
      {});
  return {outs[0], outs[1]};
}

mx::array fusedVaeUnpatchifyClipMean(const mx::array& raw) {
  if (raw.ndim() != 5 || raw.shape(0) != 1 || raw.shape(4) != 48) {
    throw std::invalid_argument("fusedVaeUnpatchifyClipMean expects (1, F, H4, W4, 48)");
  }
  int F = raw.shape(1);
  int H4 = raw.shape(2);
  int W4 = raw.shape(3);
  if (F <= 0 || H4 <= 0 || W4 <= 0) {
    throw std::invalid_argument("fusedVaeUnpatchifyClipMean dims must be positive");
  }
  uint32_t pdata[3] = {static_cast<uint32_t>(F), static_cast<uint32_t>(H4), static_cast<uint32_t>(W4)};
  mx::array params(pdata, {3}, mx::uint32);

  uint64_t total = static_cast<uint64_t>(F) * (H4 * 4) * (W4 * 4);
  constexpr int kTg = 256;
  auto outs = getVaeUnpatchifyClipMeanKernel()(
      {raw, params},
      {{F, H4 * 4, W4 * 4}},
      {mx::float32},
      makeSafeGrid2d(total, kTg),
      {kTg, 1, 1},
      {},
      std::nullopt,
      false,
      {});
  return outs[0];
}

}  // namespace ltxag
