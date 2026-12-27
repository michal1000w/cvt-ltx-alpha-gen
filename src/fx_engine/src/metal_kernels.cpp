#include "ltxfx/metal_kernels.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

namespace ltxfx {

namespace {

using KernelFn = mx::fast::CustomKernelFunction;

std::tuple<int, int, int> makeSafeGrid2d(uint64_t total_threads, int tg_x) {
  if (total_threads == 0 || tg_x <= 0) {
    throw std::invalid_argument("Invalid empty Metal dispatch grid");
  }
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

// 1. Fused RGB [0, 1] -> [-1, 1] + Centered Mirror/Reflect Pad (MathMode::Safe)
const KernelFn& getRgbReflectPadKernel(mx::Dtype out_dtype) {
  auto makeKern = [](const std::string& name, const std::string& out_t) {
    std::string src = R"METAL(
    ulong idx = (ulong)thread_position_in_grid.y * (ulong)threads_per_grid.x +
                (ulong)thread_position_in_grid.x;
    uint F      = params[0];
    uint H      = params[1];
    uint W      = params[2];
    uint pad_h  = params[3];
    uint pad_w  = params[4];
    uint top    = params[5];
    uint left   = params[6];
    uint bot    = pad_h - H - top;
    uint right  = pad_w - W - left;

    ulong total = (ulong)F * (ulong)pad_h * (ulong)pad_w;
    if (idx >= total) return;

    uint px = (uint)(idx % (ulong)pad_w);
    ulong tmp = idx / (ulong)pad_w;
    uint py = (uint)(tmp % (ulong)pad_h);
    uint f  = (uint)(tmp / (ulong)pad_h);

    int cy = (int)py - (int)top;
    int sy;
    if (H <= 1u) sy = 0;
    else if (top >= H || bot >= H) sy = clamp(cy, 0, (int)H - 1);
    else if (cy < 0) sy = -cy;
    else if (cy >= (int)H) sy = 2 * ((int)H - 1) - cy;
    else sy = cy;

    int cx = (int)px - (int)left;
    int sx;
    if (W <= 1u) sx = 0;
    else if (left >= W || right >= W) sx = clamp(cx, 0, (int)W - 1);
    else if (cx < 0) sx = -cx;
    else if (cx >= (int)W) sx = 2 * ((int)W - 1) - cx;
    else sx = cx;

    ulong src_off = (((ulong)f * (ulong)H + (ulong)sy) * (ulong)W + (ulong)sx) * 3ul;
    float r = float(rgb[src_off + 0ul]);
    float g = float(rgb[src_off + 1ul]);
    float b = float(rgb[src_off + 2ul]);
    r = !isfinite(r) ? 0.0f : clamp(r, 0.0f, 1.0f);
    g = !isfinite(g) ? 0.0f : clamp(g, 0.0f, 1.0f);
    b = !isfinite(b) ? 0.0f : clamp(b, 0.0f, 1.0f);

    ulong dst_off = idx * 3ul;
    out[dst_off + 0ul] = )METAL" + out_t + R"METAL((r * 2.0f - 1.0f);
    out[dst_off + 1ul] = )METAL" + out_t + R"METAL((g * 2.0f - 1.0f);
    out[dst_off + 2ul] = )METAL" + out_t + R"METAL((b * 2.0f - 1.0f);
)METAL";
    return mx::fast::metal_kernel(
        name, {"rgb", "params"}, {"out"}, src, "", true, false,
        mx::fast::CompileOptions(static_cast<int>(mx::fast::MathMode::Safe)));
  };
  if (out_dtype == mx::float32) {
    static const KernelFn k = makeKern("ltxfx_rgb_pad_f32", "float");
    return k;
  }
  if (out_dtype == mx::float16) {
    static const KernelFn k = makeKern("ltxfx_rgb_pad_f16", "half");
    return k;
  }
  static const KernelFn k = makeKern("ltxfx_rgb_pad_bf16", "bfloat");
  return k;
}

// 2. Bidirectional Separable 1D Mask Morphology: is_erode=0 -> max (dilate), is_erode=1 -> min (erode)
const KernelFn& getMorphMask1DKernel() {
  static const KernelFn kern = mx::fast::metal_kernel(
      "ltxfx_mask_morph_1d",
      {"src", "params"},
      {"dst"},
      R"METAL(
    ulong idx = (ulong)thread_position_in_grid.y * (ulong)threads_per_grid.x +
                (ulong)thread_position_in_grid.x;
    uint F = params[0];
    uint H = params[1];
    uint W = params[2];
    int  R = (int)params[3];
    uint axis = params[4];      // 0 = horizontal, 1 = vertical
    uint is_erode = params[5];  // 0 = dilate (max), 1 = erode (min)
    ulong total = (ulong)F * (ulong)H * (ulong)W;
    if (idx >= total) return;

    uint x = (uint)(idx % (ulong)W);
    ulong tmp = idx / (ulong)W;
    uint y = (uint)(tmp % (ulong)H);
    uint f = (uint)(tmp / (ulong)H);

    ulong frame_base = (ulong)f * (ulong)H * (ulong)W;
    float best = (is_erode != 0u) ? 1.0f : 0.0f;
    if (axis == 0u) {
        int x0 = max(0, (int)x - R);
        int x1 = min((int)W - 1, (int)x + R);
        ulong row_base = frame_base + (ulong)y * (ulong)W;
        for (int ix = x0; ix <= x1; ++ix) {
            float v = src[row_base + (ulong)ix];
            v = isfinite(v) ? clamp(v, 0.0f, 1.0f) : 0.0f;
            best = (is_erode != 0u) ? min(best, v) : max(best, v);
        }
    } else {
        int y0 = max(0, (int)y - R);
        int y1 = min((int)H - 1, (int)y + R);
        for (int iy = y0; iy <= y1; ++iy) {
            float v = src[frame_base + (ulong)iy * (ulong)W + (ulong)x];
            v = isfinite(v) ? clamp(v, 0.0f, 1.0f) : 0.0f;
            best = (is_erode != 0u) ? min(best, v) : max(best, v);
        }
    }
    dst[idx] = clamp(best, 0.0f, 1.0f);
)METAL",
      "", true, false,
      mx::fast::CompileOptions(static_cast<int>(mx::fast::MathMode::Safe)));
  return kern;
}

// 3. Mirror/Reflect Pad 1-ch Mask (with optional invert) matching RGB padding exactly!
const KernelFn& getPadMaskReflectKernel() {
  static const KernelFn kern = mx::fast::metal_kernel(
      "ltxfx_mask_pad_reflect",
      {"src", "params"},
      {"out"},
      R"METAL(
    ulong idx = (ulong)thread_position_in_grid.y * (ulong)threads_per_grid.x +
                (ulong)thread_position_in_grid.x;
    uint F      = params[0];
    uint H      = params[1];
    uint W      = params[2];
    uint pad_h  = params[3];
    uint pad_w  = params[4];
    uint top    = params[5];
    uint left   = params[6];
    uint inv    = params[7];
    uint bot    = pad_h - H - top;
    uint right  = pad_w - W - left;

    ulong total = (ulong)F * (ulong)pad_h * (ulong)pad_w;
    if (idx >= total) return;

    uint px = (uint)(idx % (ulong)pad_w);
    ulong tmp = idx / (ulong)pad_w;
    uint py = (uint)(tmp % (ulong)pad_h);
    uint f  = (uint)(tmp / (ulong)pad_h);

    int cy = (int)py - (int)top;
    int sy;
    if (H <= 1u) sy = 0;
    else if (top >= H || bot >= H) sy = clamp(cy, 0, (int)H - 1);
    else if (cy < 0) sy = -cy;
    else if (cy >= (int)H) sy = 2 * ((int)H - 1) - cy;
    else sy = cy;

    int cx = (int)px - (int)left;
    int sx;
    if (W <= 1u) sx = 0;
    else if (left >= W || right >= W) sx = clamp(cx, 0, (int)W - 1);
    else if (cx < 0) sx = -cx;
    else if (cx >= (int)W) sx = 2 * ((int)W - 1) - cx;
    else sx = cx;

    float v = src[((ulong)f * (ulong)H + (ulong)sy) * (ulong)W + (ulong)sx];
    v = isfinite(v) ? clamp(v, 0.0f, 1.0f) : 0.0f;
    if (inv != 0u) v = 1.0f - v;
    out[idx] = v;
)METAL",
      "", true, false,
      mx::fast::CompileOptions(static_cast<int>(mx::fast::MathMode::Safe)));
  return kern;
}

// 4. Causal Temporal + 32x32 Spatial MAX-Pool -> STRICTLY BINARY {0.0f, 1.0f} Latent Mask
const KernelFn& getCausalBinaryMaxPoolLatentMaskKernel() {
  static const KernelFn kern = mx::fast::metal_kernel(
      "ltxfx_causal_binary_maxpool_mask",
      {"mask_pad", "params"},
      {"mask_lat"},
      R"METAL(
    ulong idx = (ulong)thread_position_in_grid.y * (ulong)threads_per_grid.x +
                (ulong)thread_position_in_grid.x;
    uint F  = params[0];
    uint H  = params[1];
    uint W  = params[2];
    uint LF = params[3];
    uint LH = params[4];
    uint LW = params[5];
    ulong total = (ulong)LF * (ulong)LH * (ulong)LW;
    if (idx >= total) return;

    uint lx = (uint)(idx % (ulong)LW);
    ulong tmp = idx / (ulong)LW;
    uint ly = (uint)(tmp % (ulong)LH);
    uint lt = (uint)(tmp / (ulong)LH);

    uint f0 = (lt == 0u) ? 0u : (1u + (lt - 1u) * 8u);
    uint f1 = (lt == 0u) ? 1u : min(F, 1u + lt * 8u);
    uint y0 = ly * 32u;
    uint y1 = min(H, y0 + 32u);
    uint x0 = lx * 32u;
    uint x1 = min(W, x0 + 32u);

    float best = 0.0f;
    for (uint f = f0; f < f1; ++f) {
        ulong f_off = (ulong)f * (ulong)H * (ulong)W;
        for (uint y = y0; y < y1; ++y) {
            ulong r_off = f_off + (ulong)y * (ulong)W;
            for (uint x = x0; x < x1; ++x) {
                float v = mask_pad[r_off + (ulong)x];
                if (isfinite(v) && v > best) best = v;
            }
        }
    }
    mask_lat[idx] = (best >= 0.5f) ? 1.0f : 0.0f;
)METAL",
      "", true, false,
      mx::fast::CompileOptions(static_cast<int>(mx::fast::MathMode::Safe)));
  return kern;
}

const KernelFn& getVaeUnpatchifyRgbKernel() {
  static const KernelFn kern = mx::fast::metal_kernel(
      "ltxfx_vae_unpatchify_rgb_f32",
      {"raw", "params"},
      {"rgb"},
      R"METAL(
    ulong idx = (ulong)thread_position_in_grid.y * (ulong)threads_per_grid.x +
                (ulong)thread_position_in_grid.x;
    uint F  = params[0];
    uint H4 = params[1];
    uint W4 = params[2];
    uint H  = H4 * 4u;
    uint W  = W4 * 4u;
    ulong total = (ulong)F * (ulong)H * (ulong)W;
    if (idx >= total) return;

    uint x = (uint)(idx % (ulong)W);
    ulong tmp = idx / (ulong)W;
    uint y = (uint)(tmp % (ulong)H);
    uint f = (uint)(tmp / (ulong)H);

    uint h4 = y >> 2u;
    uint q  = y & 3u;
    uint w4 = x >> 2u;
    uint r  = x & 3u;
    uint sub = r * 4u + q;
    ulong in_base = (((ulong)f * (ulong)H4 + (ulong)h4) * (ulong)W4 + (ulong)w4) * 48ul;

    float v0 = (raw[in_base + 0u  + sub] + 1.0f) * 0.5f;
    float v1 = (raw[in_base + 16u + sub] + 1.0f) * 0.5f;
    float v2 = (raw[in_base + 32u + sub] + 1.0f) * 0.5f;

    ulong out_off = idx * 3ul;
    rgb[out_off + 0ul] = !isfinite(v0) ? v0 : clamp(v0, 0.0f, 1.0f);
    rgb[out_off + 1ul] = !isfinite(v1) ? v1 : clamp(v1, 0.0f, 1.0f);
    rgb[out_off + 2ul] = !isfinite(v2) ? v2 : clamp(v2, 0.0f, 1.0f);
)METAL",
      "", true, false,
      mx::fast::CompileOptions(static_cast<int>(mx::fast::MathMode::Safe)));
  return kern;
}

const KernelFn& getVaeUnpatchifyRgbCropKernel() {
  static const KernelFn kern = mx::fast::metal_kernel(
      "ltxfx_vae_unpatchify_rgb_crop_f32",
      {"raw", "params"},
      {"rgb"},
      R"METAL(
    ulong idx = (ulong)thread_position_in_grid.y * (ulong)threads_per_grid.x +
                (ulong)thread_position_in_grid.x;
    uint F      = params[0];
    uint H4     = params[1];
    uint W4     = params[2];
    uint c_top  = params[3];
    uint c_left = params[4];
    uint c_h    = params[5];
    uint c_w    = params[6];
    ulong total = (ulong)F * (ulong)c_h * (ulong)c_w;
    if (idx >= total) return;

    uint ox = (uint)(idx % (ulong)c_w);
    ulong tmp = idx / (ulong)c_w;
    uint oy = (uint)(tmp % (ulong)c_h);
    uint f  = (uint)(tmp / (ulong)c_h);

    uint y = oy + c_top;
    uint x = ox + c_left;
    uint h4 = y >> 2u;
    uint q  = y & 3u;
    uint w4 = x >> 2u;
    uint r  = x & 3u;
    uint sub = r * 4u + q;
    ulong in_base = (((ulong)f * (ulong)H4 + (ulong)h4) * (ulong)W4 + (ulong)w4) * 48ul;

    ulong out_off = idx * 3ul;
    for (uint ch = 0u; ch < 3u; ++ch) {
        float v = (raw[in_base + ch * 16u + sub] + 1.0f) * 0.5f;
        rgb[out_off + ch] = !isfinite(v) ? v : clamp(v, 0.0f, 1.0f);
    }
)METAL",
      "", true, false,
      mx::fast::CompileOptions(static_cast<int>(mx::fast::MathMode::Safe)));
  return kern;
}

const KernelFn& getRgbCropClampKernel() {
  static const KernelFn kern = mx::fast::metal_kernel(
      "ltxfx_rgb_crop_clamp_f32",
      {"src", "params"},
      {"dst"},
      R"METAL(
    ulong idx = (ulong)thread_position_in_grid.y * (ulong)threads_per_grid.x +
                (ulong)thread_position_in_grid.x;
    uint F      = params[0];
    uint pad_h  = params[1];
    uint pad_w  = params[2];
    uint c_top  = params[3];
    uint c_left = params[4];
    uint c_h    = params[5];
    uint c_w    = params[6];
    ulong total = (ulong)F * (ulong)c_h * (ulong)c_w;
    if (idx >= total) return;

    uint ox = (uint)(idx % (ulong)c_w);
    ulong tmp = idx / (ulong)c_w;
    uint oy = (uint)(tmp % (ulong)c_h);
    uint f  = (uint)(tmp / (ulong)c_h);

    ulong src_off = (((ulong)f * (ulong)pad_h + (ulong)(oy + c_top)) * (ulong)pad_w + (ulong)(ox + c_left)) * 3ul;
    ulong dst_off = idx * 3ul;
    for (uint ch = 0u; ch < 3u; ++ch) {
        float v = src[src_off + ch];
        dst[dst_off + ch] = !isfinite(v) ? v : clamp(v, 0.0f, 1.0f);
    }
)METAL",
      "", true, false,
      mx::fast::CompileOptions(static_cast<int>(mx::fast::MathMode::Safe)));
  return kern;
}

// ---------------------------------------------------------------------------
// 7. Zero-Copy 64-Bit Custom Metal Batched-LoRA Slice Add (1..4 slices, arbitrary M)
//    2D vectorized (C/4, M) fast path: ZERO 64-bit integer divisions + 4-wide BF16 I/O!
// ---------------------------------------------------------------------------

const KernelFn& getBilinearResizeKernel() {
  static const KernelFn kern = mx::fast::metal_kernel(
      "ltxfx_bilinear_resize_f32",
      {"src", "params"},
      {"dst"},
      R"METAL(
    ulong idx = (ulong)thread_position_in_grid.y * (ulong)threads_per_grid.x +
                (ulong)thread_position_in_grid.x;
    uint F  = params[0];
    uint sh = params[1];
    uint sw = params[2];
    uint dh = params[3];
    uint dw = params[4];
    uint C  = params[5];
    ulong total = (ulong)F * (ulong)dh * (ulong)dw;
    if (idx >= total) return;

    ulong dh_dw = (ulong)dh * (ulong)dw;
    ulong f = idx / dh_dw;
    ulong rem = idx - f * dh_dw;
    uint y = (uint)(rem / (ulong)dw);
    uint x = (uint)(rem - (ulong)y * (ulong)dw);

    float fy = (float(y) + 0.5f) * (float(sh) / float(dh)) - 0.5f;
    float fx = (float(x) + 0.5f) * (float(sw) / float(dw)) - 0.5f;
    int y0 = clamp(int(floor(fy)), 0, int(sh) - 1);
    int y1 = min(y0 + 1, int(sh) - 1);
    int x0 = clamp(int(floor(fx)), 0, int(sw) - 1);
    int x1 = min(x0 + 1, int(sw) - 1);
    float ty = clamp(fy - float(y0), 0.0f, 1.0f);
    float tx = clamp(fx - float(x0), 0.0f, 1.0f);
    float w00 = (1.0f - ty) * (1.0f - tx);
    float w01 = (1.0f - ty) * tx;
    float w10 = ty * (1.0f - tx);
    float w11 = ty * tx;

    ulong fbase = f * (ulong)sh * (ulong)sw;
    ulong o00 = (fbase + (ulong)y0 * (ulong)sw + (ulong)x0) * (ulong)C;
    ulong o01 = (fbase + (ulong)y0 * (ulong)sw + (ulong)x1) * (ulong)C;
    ulong o10 = (fbase + (ulong)y1 * (ulong)sw + (ulong)x0) * (ulong)C;
    ulong o11 = (fbase + (ulong)y1 * (ulong)sw + (ulong)x1) * (ulong)C;
    ulong doff = idx * (ulong)C;
    for (uint c = 0u; c < C; ++c) {
        dst[doff + (ulong)c] =
            src[o00 + (ulong)c] * w00 + src[o01 + (ulong)c] * w01 +
            src[o10 + (ulong)c] * w10 + src[o11 + (ulong)c] * w11;
    }
)METAL",
      "", true, false,
      mx::fast::CompileOptions(static_cast<int>(mx::fast::MathMode::Safe)));
  return kern;
}

// ---------------------------------------------------------------------------
// 8. DiffVAE / VAE Encoder / DiT Kernels (64-bit safe, Dtype-Polymorphic)
// ---------------------------------------------------------------------------
const KernelFn& getNa3dKernel(mx::Dtype dt) {
  auto makeKern = [](const std::string& name, const std::string& tname) {
    std::string src = R"METAL(
    constexpr float LOG2E = 1.4426950408889634f;
    ulong tid = (ulong)thread_position_in_grid.y * (ulong)threads_per_grid.x + (ulong)thread_position_in_grid.x;
    uint sub = (uint)(tid & 15ul);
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
        ulong out_off = (((((ulong)b * T + t) * H + h) * W + w) * NH + nh) * 64ul + (ulong)sub * 4ul;
        Out[out_off + 0ul] = )METAL" + tname + R"METAL((a0 * inv_l);
        Out[out_off + 1ul] = )METAL" + tname + R"METAL((a1 * inv_l);
        Out[out_off + 2ul] = )METAL" + tname + R"METAL((a2 * inv_l);
        Out[out_off + 3ul] = )METAL" + tname + R"METAL((a3 * inv_l);
    }
)METAL";
    return mx::fast::metal_kernel(
        name, {"Q", "K", "V", "params"}, {"Out"}, src, "", true, false,
        mx::fast::CompileOptions(static_cast<int>(mx::fast::MathMode::Safe)));
  };
  if (dt == mx::bfloat16) { static const KernelFn k = makeKern("ltxfx_na3d_bf16", "bfloat"); return k; }
  if (dt == mx::float16) { static const KernelFn k = makeKern("ltxfx_na3d_fp16", "half"); return k; }
  if (dt == mx::float32) { static const KernelFn k = makeKern("ltxfx_na3d_fp32", "float"); return k; }
  throw std::invalid_argument("Unsupported na3dMetal dtype");
}

const KernelFn& getVaeQkvNormRopeKernel(mx::Dtype dt) {
  auto makeKern = [](const std::string& name, const std::string& tname) {
    std::string src = R"METAL(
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

    float q_ss = simd_sum(q0 * q0 + q1 * q1);
    float k_ss = simd_sum(k0 * k0 + k1 * k1);
    float q_inv = rsqrt(q_ss * (1.0f / 64.0f) + 1e-6f);
    float k_inv = rsqrt(k_ss * (1.0f / 64.0f) + 1e-6f);

    float qw0 = float(qw[lane * 2u]), qw1 = float(qw[lane * 2u + 1u]);
    float kw0 = float(kw[lane * 2u]), kw1 = float(kw[lane * 2u + 1u]);
    q0 = (q0 * q_inv * qw0) * 0.125f;
    q1 = (q1 * q_inv * qw1) * 0.125f;
    k0 =  k0 * k_inv * kw0;
    k1 =  k1 * k_inv * kw1;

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
        Q[out_off]      = )METAL" + tname + R"METAL((rq0);
        Q[out_off + 1u] = )METAL" + tname + R"METAL((rq1);
        K[out_off]      = )METAL" + tname + R"METAL((rk0);
        K[out_off + 1u] = )METAL" + tname + R"METAL((rk1);
        V[out_off]      = )METAL" + tname + R"METAL((v0);
        V[out_off + 1u] = )METAL" + tname + R"METAL((v1);
    }
)METAL";
    return mx::fast::metal_kernel(
        name,
        {"qkv", "bias", "qw", "kw", "cos_t", "sin_t", "cos_h", "sin_h", "cos_w", "sin_w", "params"},
        {"Q", "K", "V"}, src, "", true, false, mx::fast::CompileOptions(static_cast<int>(mx::fast::MathMode::Safe)));
  };
  if (dt == mx::bfloat16) { static const KernelFn k = makeKern("ltxfx_vae_qkv_rope_bf16", "bfloat"); return k; }
  if (dt == mx::float16) { static const KernelFn k = makeKern("ltxfx_vae_qkv_rope_fp16", "half"); return k; }
  if (dt == mx::float32) { static const KernelFn k = makeKern("ltxfx_vae_qkv_rope_fp32", "float"); return k; }
  throw std::invalid_argument("Unsupported fusedVaeQkvNormRope3d dtype");
}

const KernelFn& getSwiGluKernel(mx::Dtype dt) {
  auto makeKern = [](const std::string& name, const std::string& tname) {
    std::string src = R"METAL(
    ulong idx = (ulong)thread_position_in_grid.y * (ulong)threads_per_grid.x +
                (ulong)thread_position_in_grid.x;
    ulong num_rows = ((ulong)params[1] << 32ul) | (ulong)params[0];
    uint D = params[2];
    ulong total = num_rows * (ulong)D;
    if (idx >= total) return;

    ulong row = idx / (ulong)D;
    uint col  = (uint)(idx % (ulong)D);
    ulong in_base = row * (ulong)(2u * D);
    float g = float(gate_up[in_base + (ulong)col]);
    float u = float(gate_up[in_base + (ulong)D + (ulong)col]);
    float silu = g / (1.0f + exp(-g));
    out[idx] = )METAL" + tname + R"METAL((silu * u);
)METAL";
    return mx::fast::metal_kernel(name, {"gate_up", "params"}, {"out"}, src, "", true, false, mx::fast::CompileOptions(static_cast<int>(mx::fast::MathMode::Safe)));
  };
  if (dt == mx::bfloat16) { static const KernelFn k = makeKern("ltxfx_swiglu_bf16", "bfloat"); return k; }
  if (dt == mx::float16) { static const KernelFn k = makeKern("ltxfx_swiglu_fp16", "half"); return k; }
  if (dt == mx::float32) { static const KernelFn k = makeKern("ltxfx_swiglu_fp32", "float"); return k; }
  throw std::invalid_argument("Unsupported fusedSwiGluMetal dtype");
}

const KernelFn& getPixelNormSiluKernel(mx::Dtype dt) {
  auto makeKern = [](const std::string& name, const std::string& tname) {
    std::string src = R"METAL(
    uint lane = thread_position_in_threadgroup.x & 31u;
    uint sg_in_tg = thread_position_in_threadgroup.x >> 5u;
    uint sgs_per_tg = threads_per_threadgroup.x >> 5u;
    ulong tg_linear = (ulong)threadgroup_position_in_grid.y * (ulong)threadgroups_per_grid.x +
                      (ulong)threadgroup_position_in_grid.x;
    ulong pix = tg_linear * sgs_per_tg + sg_in_tg;

    ulong num_pix = ((ulong)params[1] << 32ul) | (ulong)params[0];
    uint C = params[2];
    bool valid = (pix < num_pix);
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
            out[base + c] = )METAL" + tname + R"METAL((s);
        }
    }
)METAL";
    return mx::fast::metal_kernel(name, {"x", "params"}, {"out"}, src, "", true, false, mx::fast::CompileOptions(static_cast<int>(mx::fast::MathMode::Safe)));
  };
  if (dt == mx::bfloat16) { static const KernelFn k = makeKern("ltxfx_pixel_norm_silu_bf16", "bfloat"); return k; }
  if (dt == mx::float16) { static const KernelFn k = makeKern("ltxfx_pixel_norm_silu_fp16", "half"); return k; }
  if (dt == mx::float32) { static const KernelFn k = makeKern("ltxfx_pixel_norm_silu_fp32", "float"); return k; }
  throw std::invalid_argument("Unsupported fusedPixelNormSilu dtype");
}

const KernelFn& getStage5CtxNormShiftKernel(mx::Dtype dt) {
  auto makeKern = [](const std::string& name, const std::string& tname) {
    std::string src = R"METAL(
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
            x_new[base + k] = )METAL" + tname + R"METAL((v[k]);
            h_mod[base + k] = )METAL" + tname + R"METAL((fma(v[k] * inv_rms, float(norm_w[c0 + k]), float(shift[c0 + k])));
        }
    }
)METAL";
    return mx::fast::metal_kernel(name, {"x", "ctx_proj", "norm_w", "shift", "params"}, {"x_new", "h_mod"}, src, "", true, false, mx::fast::CompileOptions(static_cast<int>(mx::fast::MathMode::Safe)));
  };
  if (dt == mx::bfloat16) { static const KernelFn k = makeKern("ltxfx_s5_ctx_norm_bf16", "bfloat"); return k; }
  if (dt == mx::float16) { static const KernelFn k = makeKern("ltxfx_s5_ctx_norm_fp16", "half"); return k; }
  if (dt == mx::float32) { static const KernelFn k = makeKern("ltxfx_s5_ctx_norm_fp32", "float"); return k; }
  throw std::invalid_argument("Unsupported fusedStage5CtxNormShift dtype");
}


// Per-Token Binary Masked AdaLN + RMSNorm (Mode 0 = t=sigma when m>=0.5, Mode 1 = t=0.0 when m<0.5)
const KernelFn& getAdalnRmsNormPerTokenMaskKernel() {
  static const KernelFn kern = mx::fast::metal_kernel(
      "ltxfx_adaln_rmsnorm_per_token_mask",
      {"x", "shift", "scale", "bin_mask", "params"},
      {"out"},
      R"METAL(
    uint tid = thread_position_in_threadgroup.x;
    uint lane = tid & 31u;
    uint sg = tid >> 5u;
    ulong row = (ulong)threadgroup_position_in_grid.y * (ulong)threadgroups_per_grid.x +
                (ulong)threadgroup_position_in_grid.x;
    uint N = params[0];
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

    bool is_denoise = (bin_mask[row] >= 0.5f);
    ulong m_off = (is_denoise ? 0ul : 4096ul) + (ulong)tid * 16ul;
    for (uint k = 0; k < 16u; ++k) {
        float sc = 1.0f + float(scale[m_off + k]);
        float sh = float(shift[m_off + k]);
        out[base + k] = bfloat(fma(v[k] * inv_rms, sc, sh));
    }
)METAL",
      "", true, false,
      mx::fast::CompileOptions(static_cast<int>(mx::fast::MathMode::Safe)));
  return kern;
}

// Per-Token Binary Masked Residual Gate (Mode 0 when m>=0.5, Mode 1 when m<0.5)
const KernelFn& getResidualGatePerTokenMaskKernel() {
  static const KernelFn kern = mx::fast::metal_kernel(
      "ltxfx_residual_gate_per_token_mask",
      {"x", "delta", "gate", "bin_mask", "params"},
      {"out"},
      R"METAL(
    ulong idx4 = (ulong)thread_position_in_grid.y * (ulong)threads_per_grid.x +
                 (ulong)thread_position_in_grid.x;
    uint N = params[0];
    ulong total4 = (ulong)N * 1024ul;
    if (idx4 >= total4) return;

    ulong row = idx4 >> 10ul;
    ulong col = (idx4 & 1023ul) << 2ul;
    ulong off = row * 4096ul + col;
    bool is_denoise = (bin_mask[row] >= 0.5f);
    ulong g_off = (is_denoise ? 0ul : 4096ul) + col;

    for (uint k = 0; k < 4u; ++k) {
        out[off + k] = bfloat(fma(float(delta[off + k]), float(gate[g_off + k]), float(x[off + k])));
    }
)METAL",
      "", true, false,
      mx::fast::CompileOptions(static_cast<int>(mx::fast::MathMode::Safe)));
  return kern;
}

// Single-Stream Attn1 Fused [Q, K, V, Gate] + Bias + QK RMSNorm + 3D RoPE
const KernelFn& getDitAttn1QkvgNormRopeSingleKernel() {
  static const KernelFn kern = mx::fast::metal_kernel(
      "ltxfx_dit_attn1_qkvg_norm_rope_single",
      {"qkvg", "bias", "qw", "kw", "cos_r", "sin_r", "params"},
      {"Q", "K", "V", "gate_logits"},
      R"METAL(
    uint tid = thread_position_in_threadgroup.x;
    uint lane = tid & 31u;
    uint sg = tid >> 5u;
    ulong row = (ulong)threadgroup_position_in_grid.y * (ulong)threadgroups_per_grid.x +
                (ulong)threadgroup_position_in_grid.x;
    uint N = params[0];
    if (row >= (ulong)N) return;

    uint h = tid >> 3u;
    uint d_base = (tid & 7u) << 3u;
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
    if (lane == 0u) { sm_q[sg] = q_sg; sm_k[sg] = k_sg; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float q_tot = 0.0f, k_tot = 0.0f;
    for (uint i = 0; i < 8u; ++i) { q_tot += sm_q[i]; k_tot += sm_k[i]; }
    float q_inv = rsqrt(q_tot * (1.0f / 4096.0f) + 1e-6f);
    float k_inv = rsqrt(k_tot * (1.0f / 4096.0f) + 1e-6f);

    ulong rope_base = (row * 32ul + h) * 64ul + d_base;
    ulong out_head_row = ((ulong)h * N + row) * 128ul;

    for (uint i = 0; i < 8u; ++i) {
        float cs = cos_r[rope_base + i];
        float sn = sin_r[rope_base + i];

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
)METAL",
      "", true, false,
      mx::fast::CompileOptions(static_cast<int>(mx::fast::MathMode::Safe)));
  return kern;
}

const KernelFn& getDitAttn2QgNormKernel() {
  static const KernelFn kern = mx::fast::metal_kernel(
      "ltxfx_dit_attn2_qg_norm",
      {"qg", "bias", "qw", "params"},
      {"Q", "gate_logits"},
      R"METAL(
    uint tid = thread_position_in_threadgroup.x;
    uint lane = tid & 31u;
    uint sg = tid >> 5u;
    ulong row = (ulong)threadgroup_position_in_grid.y * (ulong)threadgroups_per_grid.x +
                (ulong)threadgroup_position_in_grid.x;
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
)METAL",
      "", true, false,
      mx::fast::CompileOptions(static_cast<int>(mx::fast::MathMode::Safe)));
  return kern;
}

const KernelFn& getDitAttn2KvNormKernel() {
  static const KernelFn kern = mx::fast::metal_kernel(
      "ltxfx_dit_attn2_kv_norm",
      {"kv", "bias", "kw", "params"},
      {"K", "V"},
      R"METAL(
    uint tid = thread_position_in_threadgroup.x;
    uint lane = tid & 31u;
    uint sg = tid >> 5u;
    ulong row = (ulong)threadgroup_position_in_grid.y * (ulong)threadgroups_per_grid.x +
                (ulong)threadgroup_position_in_grid.x;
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
)METAL",
      "", true, false,
      mx::fast::CompileOptions(static_cast<int>(mx::fast::MathMode::Safe)));
  return kern;
}

const KernelFn& getSdpaGateTransposeKernel() {
  static const KernelFn kern = mx::fast::metal_kernel(
      "ltxfx_sdpa_gate_transpose",
      {"sdpa_out", "gate_logits", "params"},
      {"out"},
      R"METAL(
    ulong idx4 = (ulong)thread_position_in_grid.y * (ulong)threads_per_grid.x +
                 (ulong)thread_position_in_grid.x;
    uint N = params[0];
    ulong total4 = (ulong)N * 1024ul;
    if (idx4 >= total4) return;

    ulong row = idx4 >> 10ul;
    uint col = (uint)((idx4 & 1023ul) << 2ul);
    uint h = col >> 7u;
    uint d = col & 127u;

    float gl = float(gate_logits[row * 32ul + h]);
    float g = 2.0f / (1.0f + exp(-gl));

    ulong in_off = ((ulong)h * N + row) * 128ul + d;
    ulong out_off = row * 4096ul + col;
    for (uint k = 0; k < 4u; ++k) {
        out[out_off + k] = bfloat(float(sdpa_out[in_off + k]) * g);
    }
)METAL",
      "", true, false,
      mx::fast::CompileOptions(static_cast<int>(mx::fast::MathMode::Safe)));
  return kern;
}

const KernelFn& getDitFinalNormAdalnKernel() {
  static const KernelFn kern = mx::fast::metal_kernel(
      "ltxfx_dit_final_norm_adaln",
      {"hidden", "shift", "scale", "params"},
      {"out"},
      R"METAL(
    uint tid = thread_position_in_threadgroup.x;
    uint lane = tid & 31u;
    uint sg = tid >> 5u;
    ulong row = (ulong)threadgroup_position_in_grid.y * (ulong)threadgroups_per_grid.x +
                (ulong)threadgroup_position_in_grid.x;
    uint n_target = params[0];
    if (row >= (ulong)n_target) return;

    ulong col0 = (ulong)tid * 16ul;
    ulong base = row * 4096ul + col0;
    float v[16];
    float local_sum = 0.0f;
    for (uint k = 0; k < 16u; ++k) {
        float val = float(hidden[base + k]);
        v[k] = val;
        local_sum += val;
    }
    float sg_sum = simd_sum(local_sum);
    threadgroup float sm_sum[8];
    threadgroup float sm_var[8];
    if (lane == 0u) sm_sum[sg] = sg_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float tot_sum = 0.0f;
    for (uint i = 0; i < 8u; ++i) tot_sum += sm_sum[i];
    float mean = tot_sum * (1.0f / 4096.0f);

    float local_var = 0.0f;
    for (uint k = 0; k < 16u; ++k) {
        float d = v[k] - mean;
        v[k] = d;
        local_var = fma(d, d, local_var);
    }
    float sg_var = simd_sum(local_var);
    if (lane == 0u) sm_var[sg] = sg_var;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float tot_var = 0.0f;
    for (uint i = 0; i < 8u; ++i) tot_var += sm_var[i];
    float inv_std = rsqrt(tot_var * (1.0f / 4096.0f) + 1e-6f);

    for (uint k = 0; k < 16u; ++k) {
        float sc = 1.0f + float(scale[col0 + k]);
        float sh = float(shift[col0 + k]);
        out[base + k] = bfloat(fma(v[k] * inv_std, sc, sh));
    }
)METAL",
      "", true, false,
      mx::fast::CompileOptions(static_cast<int>(mx::fast::MathMode::Safe)));
  return kern;
}

const KernelFn& getDitPromptModulateKernel() {
  static const KernelFn kern = mx::fast::metal_kernel(
      "ltxfx_dit_prompt_modulate",
      {"text", "shift", "scale", "params"},
      {"out"},
      R"METAL(
    ulong idx4 = (ulong)thread_position_in_grid.y * (ulong)threads_per_grid.x +
                 (ulong)thread_position_in_grid.x;
    uint Nt = params[0];
    ulong total4 = (ulong)Nt * 1024ul;
    if (idx4 >= total4) return;

    ulong row = idx4 >> 10ul;
    ulong col = (idx4 & 1023ul) << 2ul;
    ulong off = row * 4096ul + col;
    for (uint k = 0; k < 4u; ++k) {
        float sc = 1.0f + float(scale[col + k]);
        float sh = float(shift[col + k]);
        out[off + k] = bfloat(fma(float(text[off + k]), sc, sh));
    }
)METAL",
      "", true, false,
      mx::fast::CompileOptions(static_cast<int>(mx::fast::MathMode::Safe)));
  return kern;
}

// Unified FP32-Math Ancestral/Deterministic Euler + Binary Mask Clamp Kernel (MathMode::Safe)
const KernelFn& getEulerAncestralMaskedStepKernel() {
  static const KernelFn kern = mx::fast::metal_kernel(
      "ltxfx_euler_ancestral_masked_step",
      {"x", "vel", "clean", "bin_mask", "step_noise", "scalars", "params"},
      {"out"},
      R"METAL(
    ulong idx = (ulong)thread_position_in_grid.y * (ulong)threads_per_grid.x +
                (ulong)thread_position_in_grid.x;
    uint N = params[0];
    ulong total = (ulong)N * 128ul;
    if (idx >= total) return;

    ulong row = idx >> 7ul;
    float m = bin_mask[row];
    float cl = float(clean[idx]);
    if (m < 0.5f) {
        out[idx] = bfloat(cl);
        return;
    }
    float sigma   = scalars[0];
    float c_x     = scalars[1];
    float c_x0    = scalars[2];
    float c_noise = scalars[3];

    float xv = float(x[idx]);
    float vv = float(vel[idx]);
    float x0 = fma(-sigma, vv, xv);
    float xn = fma(c_x, xv, c_x0 * x0);
    if (c_noise > 0.0f) {
        xn = fma(c_noise, step_noise[idx], xn);
    }
    out[idx] = bfloat(xn);
)METAL",
      "", true, false,
      mx::fast::CompileOptions(static_cast<int>(mx::fast::MathMode::Safe)));
  return kern;
}

}  // namespace

mx::array fusedRgbReflectPadMetal(
    const mx::array& rgb_fhw3,
    int pad_h,
    int pad_w,
    int pad_top,
    int pad_left,
    mx::Dtype out_dtype) {
  if (rgb_fhw3.ndim() != 4 || rgb_fhw3.shape(3) != 3) {
    throw std::invalid_argument("fusedRgbReflectPadMetal expects (F, H, W, 3)");
  }
  mx::array rgb_f32 = (rgb_fhw3.dtype() == mx::float32) ? rgb_fhw3 : mx::astype(rgb_fhw3, mx::float32);
  const int F = rgb_f32.shape(0), H = rgb_f32.shape(1), W = rgb_f32.shape(2);
  if (pad_top < 0 || pad_left < 0 || pad_h < H + pad_top || pad_w < W + pad_left) {
    throw std::invalid_argument("fusedRgbReflectPadMetal invalid pad bounds");
  }
  uint32_t pdata[7] = {
      static_cast<uint32_t>(F), static_cast<uint32_t>(H), static_cast<uint32_t>(W),
      static_cast<uint32_t>(pad_h), static_cast<uint32_t>(pad_w),
      static_cast<uint32_t>(pad_top), static_cast<uint32_t>(pad_left)};
  const uint64_t total = static_cast<uint64_t>(F) * pad_h * pad_w;
  constexpr int kTg = 256;
  return getRgbReflectPadKernel(out_dtype)(
      {rgb_f32, mx::array(pdata, {7}, mx::uint32)},
      {{1, F, pad_h, pad_w, 3}}, {out_dtype},
      makeSafeGrid2d(total, kTg), {kTg, 1, 1}, {}, std::nullopt, false, {})[0];
}

mx::array morphMaskSeparableMetal(const mx::array& mask_fhw, int radius_px) {
  if (mask_fhw.ndim() != 3) {
    throw std::invalid_argument("morphMaskSeparableMetal expects (F, H, W)");
  }
  mx::array cur = (mask_fhw.dtype() == mx::float32) ? mask_fhw : mx::astype(mask_fhw, mx::float32);
  if (radius_px == 0) {
    mx::array finite_m = mx::where(mx::isfinite(cur), cur, mx::array(0.0f, mx::float32));
    return mx::clip(finite_m, mx::array(0.0f, mx::float32), mx::array(1.0f, mx::float32));
  }
  const uint32_t is_erode = (radius_px < 0) ? 1u : 0u;
  const int r = std::clamp(std::abs(radius_px), 1, 128);
  const int F = cur.shape(0), H = cur.shape(1), W = cur.shape(2);
  const uint64_t total = static_cast<uint64_t>(F) * H * W;
  constexpr int kTg = 256;
  auto grid = makeSafeGrid2d(total, kTg);

  uint32_t ph[6] = {static_cast<uint32_t>(F), static_cast<uint32_t>(H), static_cast<uint32_t>(W),
                     static_cast<uint32_t>(r), 0u, is_erode};
  mx::array h_out = getMorphMask1DKernel()(
      {cur, mx::array(ph, {6}, mx::uint32)}, {{F, H, W}}, {mx::float32},
      grid, {kTg, 1, 1}, {}, std::nullopt, false, {})[0];

  uint32_t pv[6] = {static_cast<uint32_t>(F), static_cast<uint32_t>(H), static_cast<uint32_t>(W),
                     static_cast<uint32_t>(r), 1u, is_erode};
  return getMorphMask1DKernel()(
      {h_out, mx::array(pv, {6}, mx::uint32)}, {{F, H, W}}, {mx::float32},
      grid, {kTg, 1, 1}, {}, std::nullopt, false, {})[0];
}

mx::array padMaskReflectMetal(
    const mx::array& mask_fhw,
    int pad_h,
    int pad_w,
    int pad_top,
    int pad_left,
    bool invert_mask) {
  if (mask_fhw.ndim() != 3) {
    throw std::invalid_argument("padMaskReflectMetal expects (F, H, W)");
  }
  mx::array m_f32 = (mask_fhw.dtype() == mx::float32) ? mask_fhw : mx::astype(mask_fhw, mx::float32);
  const int F = m_f32.shape(0), H = m_f32.shape(1), W = m_f32.shape(2);
  if (pad_top < 0 || pad_left < 0 || pad_h < H + pad_top || pad_w < W + pad_left) {
    throw std::invalid_argument("padMaskReflectMetal invalid pad bounds");
  }
  uint32_t pdata[8] = {
      static_cast<uint32_t>(F), static_cast<uint32_t>(H), static_cast<uint32_t>(W),
      static_cast<uint32_t>(pad_h), static_cast<uint32_t>(pad_w),
      static_cast<uint32_t>(pad_top), static_cast<uint32_t>(pad_left),
      invert_mask ? 1u : 0u};
  const uint64_t total = static_cast<uint64_t>(F) * pad_h * pad_w;
  constexpr int kTg = 256;
  return getPadMaskReflectKernel()(
      {m_f32, mx::array(pdata, {8}, mx::uint32)},
      {{F, pad_h, pad_w}}, {mx::float32},
      makeSafeGrid2d(total, kTg), {kTg, 1, 1}, {}, std::nullopt, false, {})[0];
}

mx::array causalBinaryMaxPoolLatentMaskMetal(const mx::array& mask_padded_fhw) {
  if (mask_padded_fhw.ndim() != 3) {
    throw std::invalid_argument("causalBinaryMaxPoolLatentMaskMetal expects (F, pad_h, pad_w)");
  }
  const int F = mask_padded_fhw.shape(0);
  const int H = mask_padded_fhw.shape(1);
  const int W = mask_padded_fhw.shape(2);
  if (F <= 0 || H <= 0 || W <= 0 || (H % 32) != 0 || (W % 32) != 0 || ((F - 1) % 8) != 0) {
    throw std::invalid_argument("causalBinaryMaxPoolLatentMaskMetal requires H%32==0, W%32==0, (F-1)%8==0");
  }
  const int LF = 1 + (F - 1) / 8;
  const int LH = H / 32;
  const int LW = W / 32;
  mx::array m_f32 = (mask_padded_fhw.dtype() == mx::float32) ? mask_padded_fhw : mx::astype(mask_padded_fhw, mx::float32);
  uint32_t pdata[6] = {
      static_cast<uint32_t>(F), static_cast<uint32_t>(H), static_cast<uint32_t>(W),
      static_cast<uint32_t>(LF), static_cast<uint32_t>(LH), static_cast<uint32_t>(LW)};
  const uint64_t total = static_cast<uint64_t>(LF) * LH * LW;
  constexpr int kTg = 256;
  return getCausalBinaryMaxPoolLatentMaskKernel()(
      {m_f32, mx::array(pdata, {6}, mx::uint32)}, {{1, 1, LF, LH, LW}}, {mx::float32},
      makeSafeGrid2d(total, kTg), {kTg, 1, 1}, {}, std::nullopt, false, {})[0];
}

mx::array fusedVaeUnpatchifyRgbMetal(const mx::array& raw48_fp32) {
  if (raw48_fp32.ndim() != 5 || raw48_fp32.shape(0) != 1 || raw48_fp32.shape(4) != 48) {
    throw std::invalid_argument("fusedVaeUnpatchifyRgbMetal expects (1, F, H/4, W/4, 48)");
  }
  mx::array raw = (raw48_fp32.dtype() == mx::float32) ? raw48_fp32 : mx::astype(raw48_fp32, mx::float32);
  const int F = raw.shape(1), H4 = raw.shape(2), W4 = raw.shape(3);
  uint32_t pdata[3] = {static_cast<uint32_t>(F), static_cast<uint32_t>(H4), static_cast<uint32_t>(W4)};
  const uint64_t total = static_cast<uint64_t>(F) * (H4 * 4ULL) * (W4 * 4ULL);
  constexpr int kTg = 256;
  return getVaeUnpatchifyRgbKernel()(
      {raw, mx::array(pdata, {3}, mx::uint32)}, {{F, H4 * 4, W4 * 4, 3}}, {mx::float32},
      makeSafeGrid2d(total, kTg), {kTg, 1, 1}, {}, std::nullopt, false, {})[0];
}

mx::array fusedVaeUnpatchifyRgbCropMetal(
    const mx::array& raw48_fp32,
    int crop_top,
    int crop_left,
    int crop_h,
    int crop_w) {
  if (raw48_fp32.ndim() != 5 || raw48_fp32.shape(0) != 1 || raw48_fp32.shape(4) != 48) {
    throw std::invalid_argument("fusedVaeUnpatchifyRgbCropMetal expects (1, F, H/4, W/4, 48)");
  }
  mx::array raw = (raw48_fp32.dtype() == mx::float32) ? raw48_fp32 : mx::astype(raw48_fp32, mx::float32);
  const int F = raw.shape(1), H4 = raw.shape(2), W4 = raw.shape(3);
  if (crop_top < 0 || crop_left < 0 || crop_h <= 0 || crop_w <= 0 ||
      crop_top + crop_h > H4 * 4 || crop_left + crop_w > W4 * 4) {
    throw std::invalid_argument("fusedVaeUnpatchifyRgbCropMetal crop out of bounds");
  }
  uint32_t pdata[7] = {
      static_cast<uint32_t>(F), static_cast<uint32_t>(H4), static_cast<uint32_t>(W4),
      static_cast<uint32_t>(crop_top), static_cast<uint32_t>(crop_left),
      static_cast<uint32_t>(crop_h), static_cast<uint32_t>(crop_w)};
  const uint64_t total = static_cast<uint64_t>(F) * crop_h * crop_w;
  constexpr int kTg = 256;
  return getVaeUnpatchifyRgbCropKernel()(
      {raw, mx::array(pdata, {7}, mx::uint32)}, {{F, crop_h, crop_w, 3}}, {mx::float32},
      makeSafeGrid2d(total, kTg), {kTg, 1, 1}, {}, std::nullopt, false, {})[0];
}

mx::array fusedRgbCropClampMetal(
    const mx::array& rgb_fhw3,
    int crop_top,
    int crop_left,
    int crop_h,
    int crop_w) {
  if (rgb_fhw3.ndim() != 4 || rgb_fhw3.shape(3) != 3) {
    throw std::invalid_argument("fusedRgbCropClampMetal expects (F, H, W, 3)");
  }
  mx::array in = (rgb_fhw3.dtype() == mx::float32) ? rgb_fhw3 : mx::astype(rgb_fhw3, mx::float32);
  const int F = in.shape(0), pad_h = in.shape(1), pad_w = in.shape(2);
  if (crop_top < 0 || crop_left < 0 || crop_h <= 0 || crop_w <= 0 ||
      crop_top + crop_h > pad_h || crop_left + crop_w > pad_w) {
    throw std::invalid_argument("fusedRgbCropClampMetal crop out of bounds");
  }
  uint32_t pdata[7] = {
      static_cast<uint32_t>(F), static_cast<uint32_t>(pad_h), static_cast<uint32_t>(pad_w),
      static_cast<uint32_t>(crop_top), static_cast<uint32_t>(crop_left),
      static_cast<uint32_t>(crop_h), static_cast<uint32_t>(crop_w)};
  const uint64_t total = static_cast<uint64_t>(F) * crop_h * crop_w;
  constexpr int kTg = 256;
  return getRgbCropClampKernel()(
      {in, mx::array(pdata, {7}, mx::uint32)}, {{F, crop_h, crop_w, 3}}, {mx::float32},
      makeSafeGrid2d(total, kTg), {kTg, 1, 1}, {}, std::nullopt, false, {})[0];
}

mx::array bilinearResizeFramesMetal(
    const mx::array& frames_fhwc,
    int dst_h,
    int dst_w) {
  if (frames_fhwc.ndim() != 4 || dst_h <= 0 || dst_w <= 0) {
    throw std::invalid_argument("bilinearResizeFramesMetal expects (F, H, W, C) and positive dst dims");
  }
  const int F = frames_fhwc.shape(0);
  const int sh = frames_fhwc.shape(1);
  const int sw = frames_fhwc.shape(2);
  const int C = frames_fhwc.shape(3);
  if (F <= 0 || sh <= 0 || sw <= 0 || (C != 1 && C != 3 && C != 4)) {
    throw std::invalid_argument("bilinearResizeFramesMetal expects C in {1, 3, 4}");
  }
  mx::array src = (frames_fhwc.dtype() == mx::float32) ? frames_fhwc : mx::astype(frames_fhwc, mx::float32);
  if (sh == dst_h && sw == dst_w) return src;
  uint32_t pdata[6] = {
      static_cast<uint32_t>(F), static_cast<uint32_t>(sh), static_cast<uint32_t>(sw),
      static_cast<uint32_t>(dst_h), static_cast<uint32_t>(dst_w), static_cast<uint32_t>(C)};
  const uint64_t total = static_cast<uint64_t>(F) * dst_h * dst_w;
  constexpr int kTg = 256;
  return getBilinearResizeKernel()(
      {src, mx::array(pdata, {6}, mx::uint32)}, {{F, dst_h, dst_w, C}}, {mx::float32},
      makeSafeGrid2d(total, kTg), {kTg, 1, 1}, {}, std::nullopt, false, {})[0];
}


mx::array na3dMetal(
    const mx::array& q,
    const mx::array& k,
    const mx::array& v,
    int kt,
    int kh,
    int kw) {
  if (q.ndim() != 6 || q.shape(5) != 64 || k.shape() != q.shape() || v.shape() != q.shape()) {
    throw std::invalid_argument("na3dMetal expects matching (B, NH, T, H, W, 64) Q/K/V");
  }
  if (kt <= 0 || kh <= 0 || kw <= 0) {
    throw std::invalid_argument("na3dMetal requires positive kernel sizes kt, kh, kw");
  }
  const mx::Dtype dt = q.dtype();
  const int B = q.shape(0), NH = q.shape(1), T = q.shape(2), H = q.shape(3), W = q.shape(4);
  uint32_t pdata[8] = {
      static_cast<uint32_t>(T), static_cast<uint32_t>(H), static_cast<uint32_t>(W),
      static_cast<uint32_t>(NH), static_cast<uint32_t>(std::min(kt, T)),
      static_cast<uint32_t>(std::min(kh, H)), static_cast<uint32_t>(std::min(kw, W)),
      static_cast<uint32_t>(B)};
  const uint64_t total_threads = static_cast<uint64_t>(B) * NH * T * H * W * 16ULL;
  constexpr int kTg = 128;
  return getNa3dKernel(dt)(
      {q, k, v, mx::array(pdata, {8}, mx::uint32)}, {{B, T, H, W, NH, 64}}, {dt},
      makeSafeGrid2d(total_threads, kTg), {kTg, 1, 1}, {}, std::nullopt, false, {})[0];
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
  const mx::Dtype dt = qkv_raw.dtype();
  const int B = qkv_raw.shape(0), T = qkv_raw.shape(1), H = qkv_raw.shape(2), W = qkv_raw.shape(3);
  uint32_t pdata[5] = {
      static_cast<uint32_t>(B), static_cast<uint32_t>(T), static_cast<uint32_t>(H),
      static_cast<uint32_t>(W), static_cast<uint32_t>(num_heads)};
  const uint64_t total_heads = static_cast<uint64_t>(B) * T * H * W * num_heads;
  constexpr int kSgsPerTg = 4;
  const uint64_t num_tg = (total_heads + kSgsPerTg - 1) / kSgsPerTg;
  constexpr int kTgX = kSgsPerTg * 32;
  mx::Shape out_shape = {B, num_heads, T, H, W, 64};
  auto outs = getVaeQkvNormRopeKernel(dt)(
      {qkv_raw, qkv_bias, q_norm_w, k_norm_w, cos_t, sin_t, cos_h, sin_h, cos_w, sin_w,
       mx::array(pdata, {5}, mx::uint32)},
      {out_shape, out_shape, out_shape}, {dt, dt, dt},
      makeSafeGrid2d(num_tg * static_cast<uint64_t>(kTgX), kTgX), {kTgX, 1, 1},
      {}, std::nullopt, false, {});
  return {outs[0], outs[1], outs[2]};
}

mx::array fusedSwiGluMetal(const mx::array& gate_up) {
  if (gate_up.ndim() < 1 || (gate_up.shape(-1) % 2) != 0 || gate_up.shape(-1) <= 0) {
    throw std::invalid_argument("fusedSwiGluMetal expects even positive last dimension");
  }
  const mx::Dtype dt = gate_up.dtype();
  const int D = gate_up.shape(-1) / 2;
  uint64_t num_rows = 1;
  mx::Shape out_shape = gate_up.shape();
  out_shape.back() = D;
  for (size_t i = 0; i + 1 < out_shape.size(); ++i) num_rows *= static_cast<uint64_t>(out_shape[i]);
  uint32_t pdata[3] = {
      static_cast<uint32_t>(num_rows & 0xFFFFFFFFULL),
      static_cast<uint32_t>(num_rows >> 32ULL),
      static_cast<uint32_t>(D)};
  const uint64_t total = num_rows * static_cast<uint64_t>(D);
  constexpr int kTg = 256;
  return getSwiGluKernel(dt)(
      {gate_up, mx::array(pdata, {3}, mx::uint32)}, {out_shape}, {dt},
      makeSafeGrid2d(total, kTg), {kTg, 1, 1}, {}, std::nullopt, false, {})[0];
}

mx::array fusedPixelNormSilu(const mx::array& x) {
  if (x.ndim() != 5 || x.shape(4) <= 0) {
    throw std::invalid_argument("fusedPixelNormSilu expects (B, T, H, W, C)");
  }
  const mx::Dtype dt = x.dtype();
  const uint64_t num_pix = static_cast<uint64_t>(x.shape(0)) * x.shape(1) * x.shape(2) * x.shape(3);
  const int C = x.shape(4);
  uint32_t pdata[3] = {
      static_cast<uint32_t>(num_pix & 0xFFFFFFFFULL),
      static_cast<uint32_t>(num_pix >> 32ULL),
      static_cast<uint32_t>(C)};
  constexpr int kSgsPerTg = 4;
  const uint64_t num_tg = (num_pix + kSgsPerTg - 1) / kSgsPerTg;
  constexpr int kTgX = kSgsPerTg * 32;
  return getPixelNormSiluKernel(dt)(
      {x, mx::array(pdata, {3}, mx::uint32)}, {x.shape()}, {dt},
      makeSafeGrid2d(num_tg * static_cast<uint64_t>(kTgX), kTgX), {kTgX, 1, 1},
      {}, std::nullopt, false, {})[0];
}

std::pair<mx::array, mx::array> fusedStage5CtxNormShift(
    const mx::array& x,
    const mx::array& ctx_proj,
    const mx::array& norm_w_folded,
    const mx::array& shift) {
  if (x.ndim() != 5 || x.shape(4) != 256 || ctx_proj.shape() != x.shape()) {
    throw std::invalid_argument("fusedStage5CtxNormShift expects matching (B, F, H4, W4, 256)");
  }
  const mx::Dtype dt = x.dtype();
  const uint64_t num_vox = static_cast<uint64_t>(x.shape(0)) * x.shape(1) * x.shape(2) * x.shape(3);
  uint32_t pdata[2] = {
      static_cast<uint32_t>(num_vox & 0xFFFFFFFFULL),
      static_cast<uint32_t>(num_vox >> 32ULL)};
  constexpr int kSgsPerTg = 4;
  const uint64_t num_tg = (num_vox + kSgsPerTg - 1) / kSgsPerTg;
  constexpr int kTgX = kSgsPerTg * 32;
  auto outs = getStage5CtxNormShiftKernel(dt)(
      {x, ctx_proj, norm_w_folded, shift, mx::array(pdata, {2}, mx::uint32)},
      {x.shape(), x.shape()}, {dt, dt},
      makeSafeGrid2d(num_tg * static_cast<uint64_t>(kTgX), kTgX), {kTgX, 1, 1},
      {}, std::nullopt, false, {});
  return {outs[0], outs[1]};
}


mx::array fusedAdalnRmsNormPerTokenMask(
    const mx::array& x,
    const mx::array& shift,
    const mx::array& scale,
    const mx::array& binary_mask_n_fp32) {
  if (x.ndim() != 2 || x.shape(0) <= 0 || x.shape(1) != 4096 ||
      binary_mask_n_fp32.ndim() != 1 || binary_mask_n_fp32.shape(0) != x.shape(0)) {
    throw std::invalid_argument("fusedAdalnRmsNormPerTokenMask invalid shapes");
  }
  const int N = x.shape(0);
  uint32_t pdata[1] = {static_cast<uint32_t>(N)};
  mx::array m_f32 = (binary_mask_n_fp32.dtype() == mx::float32)
                        ? binary_mask_n_fp32
                        : mx::astype(binary_mask_n_fp32, mx::float32);
  return getAdalnRmsNormPerTokenMaskKernel()(
      {x, shift, scale, m_f32, mx::array(pdata, {1}, mx::uint32)}, {{N, 4096}}, {mx::bfloat16},
      makeSafeGrid2d(static_cast<uint64_t>(N) * 256ULL, 256), {256, 1, 1},
      {}, std::nullopt, false, {})[0];
}

mx::array fusedResidualGatePerTokenMask(
    const mx::array& x,
    const mx::array& delta,
    const mx::array& gate,
    const mx::array& binary_mask_n_fp32) {
  if (x.ndim() != 2 || x.shape(1) != 4096 || delta.shape() != x.shape() ||
      binary_mask_n_fp32.ndim() != 1 || binary_mask_n_fp32.shape(0) != x.shape(0)) {
    throw std::invalid_argument("fusedResidualGatePerTokenMask invalid shapes");
  }
  const int N = x.shape(0);
  uint32_t pdata[1] = {static_cast<uint32_t>(N)};
  mx::array m_f32 = (binary_mask_n_fp32.dtype() == mx::float32)
                        ? binary_mask_n_fp32
                        : mx::astype(binary_mask_n_fp32, mx::float32);
  return getResidualGatePerTokenMaskKernel()(
      {x, delta, gate, m_f32, mx::array(pdata, {1}, mx::uint32)}, {{N, 4096}}, {mx::bfloat16},
      makeSafeGrid2d(static_cast<uint64_t>(N) * 1024ULL, 256), {256, 1, 1},
      {}, std::nullopt, false, {})[0];
}

std::tuple<mx::array, mx::array, mx::array, mx::array> fusedDitAttn1QkvgNormRopeSingle(
    const mx::array& qkvg,
    const mx::array& bias,
    const mx::array& q_norm_w,
    const mx::array& k_norm_w,
    const mx::array& cos_rope,
    const mx::array& sin_rope) {
  if (qkvg.ndim() != 2 || qkvg.shape(0) <= 0 || qkvg.shape(1) != 12320) {
    throw std::invalid_argument("fusedDitAttn1QkvgNormRopeSingle expects (N, 12320)");
  }
  const int N = qkvg.shape(0);
  if (cos_rope.ndim() < 1 || sin_rope.ndim() < 1 || cos_rope.shape(0) < N || sin_rope.shape(0) < N) {
    throw std::invalid_argument("fusedDitAttn1QkvgNormRopeSingle RoPE table shorter than N");
  }
  uint32_t pdata[1] = {static_cast<uint32_t>(N)};
  auto outs = getDitAttn1QkvgNormRopeSingleKernel()(
      {qkvg, bias, q_norm_w, k_norm_w, cos_rope, sin_rope, mx::array(pdata, {1}, mx::uint32)},
      {{1, 32, N, 128}, {1, 32, N, 128}, {1, 32, N, 128}, {N, 32}},
      {mx::bfloat16, mx::bfloat16, mx::bfloat16, mx::bfloat16},
      makeSafeGrid2d(static_cast<uint64_t>(N) * 256ULL, 256), {256, 1, 1},
      {}, std::nullopt, false, {});
  return {outs[0], outs[1], outs[2], outs[3]};
}

std::pair<mx::array, mx::array> fusedDitAttn2QgNorm(
    const mx::array& qg,
    const mx::array& bias,
    const mx::array& q_norm_w) {
  if (qg.ndim() != 2 || qg.shape(0) <= 0 || qg.shape(1) != 4128) {
    throw std::invalid_argument("fusedDitAttn2QgNorm expects (N, 4128)");
  }
  const int N = qg.shape(0);
  uint32_t pdata[1] = {static_cast<uint32_t>(N)};
  auto outs = getDitAttn2QgNormKernel()(
      {qg, bias, q_norm_w, mx::array(pdata, {1}, mx::uint32)},
      {{1, 32, N, 128}, {N, 32}}, {mx::bfloat16, mx::bfloat16},
      makeSafeGrid2d(static_cast<uint64_t>(N) * 256ULL, 256), {256, 1, 1},
      {}, std::nullopt, false, {});
  return {outs[0], outs[1]};
}

std::pair<mx::array, mx::array> fusedDitAttn2KvNorm(
    const mx::array& kv,
    const mx::array& bias,
    const mx::array& k_norm_w) {
  if (kv.ndim() != 2 || kv.shape(0) <= 0 || kv.shape(1) != 8192) {
    throw std::invalid_argument("fusedDitAttn2KvNorm expects (Nt, 8192)");
  }
  const int Nt = kv.shape(0);
  uint32_t pdata[1] = {static_cast<uint32_t>(Nt)};
  auto outs = getDitAttn2KvNormKernel()(
      {kv, bias, k_norm_w, mx::array(pdata, {1}, mx::uint32)},
      {{1, 32, Nt, 128}, {1, 32, Nt, 128}}, {mx::bfloat16, mx::bfloat16},
      makeSafeGrid2d(static_cast<uint64_t>(Nt) * 256ULL, 256), {256, 1, 1},
      {}, std::nullopt, false, {});
  return {outs[0], outs[1]};
}

mx::array fusedSdpaGateTranspose(const mx::array& sdpa_out, const mx::array& gate_logits) {
  if (sdpa_out.ndim() != 4 || sdpa_out.shape(0) != 1 || sdpa_out.shape(1) != 32 || sdpa_out.shape(3) != 128) {
    throw std::invalid_argument("fusedSdpaGateTranspose expects (1, 32, N, 128)");
  }
  const int N = sdpa_out.shape(2);
  uint32_t pdata[1] = {static_cast<uint32_t>(N)};
  return getSdpaGateTransposeKernel()(
      {sdpa_out, gate_logits, mx::array(pdata, {1}, mx::uint32)}, {{N, 4096}}, {mx::bfloat16},
      makeSafeGrid2d(static_cast<uint64_t>(N) * 1024ULL, 256), {256, 1, 1},
      {}, std::nullopt, false, {})[0];
}

mx::array fusedDitFinalNormAdalnMetal(
    const mx::array& hidden,
    const mx::array& out_shift,
    const mx::array& out_scale,
    uint32_t n_target) {
  if (hidden.ndim() != 2 || hidden.shape(1) != 4096 || n_target == 0 ||
      static_cast<int>(n_target) > hidden.shape(0)) {
    throw std::invalid_argument("fusedDitFinalNormAdalnMetal invalid shape or n_target");
  }
  uint32_t pdata[1] = {n_target};
  return getDitFinalNormAdalnKernel()(
      {hidden, out_shift, out_scale, mx::array(pdata, {1}, mx::uint32)},
      {{static_cast<int>(n_target), 4096}}, {mx::bfloat16},
      makeSafeGrid2d(static_cast<uint64_t>(n_target) * 256ULL, 256), {256, 1, 1},
      {}, std::nullopt, false, {})[0];
}

mx::array fusedDitPromptModulateMetal(
    const mx::array& text_bf16,
    const mx::array& vp_shift,
    const mx::array& vp_scale) {
  if (text_bf16.ndim() != 2 || text_bf16.shape(0) <= 0 || text_bf16.shape(1) != 4096) {
    throw std::invalid_argument("fusedDitPromptModulateMetal expects (Nt, 4096)");
  }
  const int Nt = text_bf16.shape(0);
  uint32_t pdata[1] = {static_cast<uint32_t>(Nt)};
  return getDitPromptModulateKernel()(
      {text_bf16, vp_shift, vp_scale, mx::array(pdata, {1}, mx::uint32)}, {{Nt, 4096}}, {mx::bfloat16},
      makeSafeGrid2d(static_cast<uint64_t>(Nt) * 1024ULL, 256), {256, 1, 1},
      {}, std::nullopt, false, {})[0];
}


mx::array fusedEulerAncestralMaskedStepMetal(
    const mx::array& x_bf16,
    const mx::array& vel_bf16,
    const mx::array& clean_bf16,
    const mx::array& binary_mask_n_fp32,
    const mx::array& step_noise_fp32,
    float sigma,
    float c_x,
    float c_x0,
    float c_noise) {
  if (x_bf16.ndim() != 2 || x_bf16.shape(1) != 128 ||
      vel_bf16.shape() != x_bf16.shape() || clean_bf16.shape() != x_bf16.shape() ||
      binary_mask_n_fp32.ndim() != 1 || binary_mask_n_fp32.shape(0) != x_bf16.shape(0)) {
    throw std::invalid_argument("fusedEulerAncestralMaskedStepMetal shape mismatch");
  }
  const int N = x_bf16.shape(0);
  if (c_noise > 0.0f && static_cast<int64_t>(step_noise_fp32.size()) < static_cast<int64_t>(N) * 128LL) {
    throw std::invalid_argument("fusedEulerAncestralMaskedStepMetal requires full step_noise when c_noise > 0");
  }
  mx::array m_f32 = (binary_mask_n_fp32.dtype() == mx::float32)
                        ? binary_mask_n_fp32
                        : mx::astype(binary_mask_n_fp32, mx::float32);
  mx::array sn_f32 = (step_noise_fp32.dtype() == mx::float32)
                         ? step_noise_fp32
                         : mx::astype(step_noise_fp32, mx::float32);
  float scalars[4] = {sigma, c_x, c_x0, c_noise};
  uint32_t pdata[1] = {static_cast<uint32_t>(N)};
  const uint64_t total = static_cast<uint64_t>(N) * 128ULL;
  constexpr int kTg = 256;
  return getEulerAncestralMaskedStepKernel()(
      {mx::astype(x_bf16, mx::bfloat16), mx::astype(vel_bf16, mx::bfloat16),
       mx::astype(clean_bf16, mx::bfloat16), m_f32, sn_f32,
       mx::array(scalars, {4}, mx::float32), mx::array(pdata, {1}, mx::uint32)},
      {{N, 128}}, {mx::bfloat16},
      makeSafeGrid2d(total, kTg), {kTg, 1, 1}, {}, std::nullopt, false, {})[0];
}

namespace {

const KernelFn& getApgGuidedVelocityKernel() {
  static const KernelFn kern = mx::fast::metal_kernel(
      "ltxfx_apg_guided_velocity_bf16",
      {"v_cond", "v_uncond", "scalars", "params"},
      {"v_out"},
      R"METAL(
    uint tid = thread_position_in_threadgroup.x;  // 0..127
    ulong tok = (ulong)threadgroup_position_in_grid.y * (ulong)threadgroups_per_grid.x +
                (ulong)threadgroup_position_in_grid.x;
    ulong N = (ulong)params[0];
    if (tok >= N) return;

    float g_minus_1 = scalars[0];
    float par_w     = scalars[1];
    float norm_cap  = scalars[2];

    ulong off = tok * 128ul + (ulong)tid;
    float vc = (float)v_cond[off];
    float vu = (float)v_uncond[off];
    vc = isfinite(vc) ? vc : 0.0f;
    vu = isfinite(vu) ? vu : 0.0f;
    float diff = vc - vu;

    // 4-warp SIMD reduction across 128 channels -> vc_norm_sq and dot(diff, vc)
    threadgroup float tg_vc2[4];
    threadgroup float tg_dot[4];
    threadgroup float tg_dn2[4];
    uint warp = tid >> 5u;
    uint lane = tid & 31u;

    float s_vc2 = simd_sum(vc * vc);
    float s_dot = simd_sum(diff * vc);
    if (lane == 0u) {
        tg_vc2[warp] = s_vc2;
        tg_dot[warp] = s_dot;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float vc_norm_sq = tg_vc2[0] + tg_vc2[1] + tg_vc2[2] + tg_vc2[3] + 1e-6f;
    float dot_val    = tg_dot[0] + tg_dot[1] + tg_dot[2] + tg_dot[3];
    float proj_coeff = dot_val / vc_norm_sq;
    float diff_par   = proj_coeff * vc;
    float diff_orth  = diff - diff_par;
    float diff_apg   = par_w * diff_par + diff_orth;

    float s_dn2 = simd_sum(diff_apg * diff_apg);
    if (lane == 0u) tg_dn2[warp] = s_dn2;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float d_norm = sqrt(tg_dn2[0] + tg_dn2[1] + tg_dn2[2] + tg_dn2[3] + 1e-6f);
    float v_norm = sqrt(vc_norm_sq);
    float scale  = min(1.0f, (norm_cap * v_norm) / d_norm);
    float guided = vc + g_minus_1 * (diff_apg * scale);
    v_out[off] = bfloat(isfinite(guided) ? guided : vc);
)METAL",
      "", true, false,
      mx::fast::CompileOptions(static_cast<int>(mx::fast::MathMode::Safe)));
  return kern;
}

}  // namespace

mx::array fusedApgGuidedVelocityMetal(
    const mx::array& v_cond_bf16,
    const mx::array& v_uncond_bf16,
    float guidance_scale,
    float par_weight,
    float norm_cap) {
  if (v_cond_bf16.ndim() != 2 || v_cond_bf16.shape(0) <= 0 || v_cond_bf16.shape(1) != 128 ||
      v_uncond_bf16.shape() != v_cond_bf16.shape()) {
    throw std::invalid_argument("fusedApgGuidedVelocityMetal expects non-empty (N, 128) bf16 tensors");
  }
  const int N = v_cond_bf16.shape(0);
  const float safe_g = std::isfinite(guidance_scale) ? guidance_scale : 1.0f;
  const float safe_pw = std::isfinite(par_weight) ? par_weight : 0.25f;
  const float safe_cap = (std::isfinite(norm_cap) && norm_cap >= 0.0f) ? norm_cap : 0.0f;
  float scalars[3] = {safe_g - 1.0f, safe_pw, safe_cap};
  uint32_t pdata[1] = {static_cast<uint32_t>(N)};
  constexpr int kTg = 128;
  return getApgGuidedVelocityKernel()(
      {mx::astype(v_cond_bf16, mx::bfloat16), mx::astype(v_uncond_bf16, mx::bfloat16),
       mx::array(scalars, {3}, mx::float32), mx::array(pdata, {1}, mx::uint32)},
      {{N, 128}}, {mx::bfloat16},
      makeSafeGrid2d(static_cast<uint64_t>(N) * 128ULL, kTg), {kTg, 1, 1},
      {}, std::nullopt, false, {})[0];
}

}  // namespace ltxfx
