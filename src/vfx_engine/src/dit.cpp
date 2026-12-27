#include "ltxvfx/dit.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "ltxvfx/metal_kernels.h"

namespace ltxvfx {

namespace {

constexpr float kPi = 3.14159265358979323846f;
constexpr float kSqrt2OverPi = 0.7978845608028654f;

std::vector<mx::array> geluTanhUncompiled(const std::vector<mx::array>& inputs) {
  const mx::array& x = inputs[0];
  mx::array x3 = mx::multiply(mx::multiply(x, x), x);
  mx::array inner = mx::multiply(
      mx::array(kSqrt2OverPi, x.dtype()),
      mx::add(x, mx::multiply(mx::array(0.044715f, x.dtype()), x3)));
  return {mx::multiply(
      mx::multiply(mx::array(0.5f, x.dtype()), x),
      mx::add(mx::array(1.0f, x.dtype()), mx::tanh(inner)))};
}

mx::array geluTanh(const mx::array& x) {
  static auto compiled = mx::compile(
      std::function<std::vector<mx::array>(const std::vector<mx::array>&)>(geluTanhUncompiled),
      /*shapeless=*/true);
  return compiled({x})[0];
}

std::vector<mx::array> eulerStepUncompiled(const std::vector<mx::array>& inputs) {
  mx::array t_fp32 = mx::astype(inputs[0], mx::float32);
  mx::array v_fp32 = mx::astype(inputs[1], mx::float32);
  const mx::array& dt = inputs[2];
  return {mx::astype(mx::add(t_fp32, mx::multiply(v_fp32, dt)), mx::bfloat16)};
}

mx::array eulerStepUpdate(const mx::array& target_bf16, const mx::array& vel_bf16, float dt_val) {
  static auto compiled = mx::compile(
      std::function<std::vector<mx::array>(const std::vector<mx::array>&)>(eulerStepUncompiled),
      /*shapeless=*/true);
  mx::array dt_arr(dt_val, mx::float32);
  return compiled({target_bf16, vel_bf16, dt_arr})[0];
}

mx::array siluFp32(const mx::array& x) {
  return mx::multiply(x, mx::sigmoid(x));
}

mx::array linearFp32(const LinearWeights& lw, const mx::array& x_fp32) {
  mx::array w = lw.quantized
                    ? mx::astype(mx::dequantize(lw.weight, *lw.scales, lw.biases, lw.group_size, lw.bits), mx::float32)
                    : mx::astype(lw.weight, mx::float32);
  mx::array y = mx::matmul(x_fp32, mx::transpose(w));
  if (lw.lora.present) {
    mx::array h = mx::matmul(x_fp32, mx::transpose(mx::astype(lw.lora.a, mx::float32)));
    y = mx::add(y, mx::matmul(h, mx::transpose(mx::astype(lw.lora.b, mx::float32))));
  }
  if (lw.bias.has_value()) {
    y = mx::add(y, mx::astype(*lw.bias, mx::float32));
  }
  return y;
}

std::vector<int> planAxisTileStarts(int total, int tile) {
  if (total <= tile) return {0};
  const int max_stride = std::max(1, tile / 2);
  const int num_tiles = 1 + (total - tile + max_stride - 1) / max_stride;
  std::vector<int> starts;
  starts.reserve(static_cast<size_t>(num_tiles));
  for (int i = 0; i < num_tiles; ++i) {
    int st = (num_tiles == 1)
                 ? 0
                 : static_cast<int>(std::lround(
                       static_cast<double>(i) * static_cast<double>(total - tile) /
                       static_cast<double>(num_tiles - 1)));
    st = std::clamp(st, 0, total - tile);
    if (starts.empty() || starts.back() != st) starts.push_back(st);
  }
  if (starts.back() != total - tile) starts.push_back(total - tile);
  return starts;
}

// Build 80 KB broadcast (1, 1, 1, n_target + n_ref) additive SDPA attention bias for Clean-Plate:
//   - All n_target target tokens: 0.0 (unmasked -> softmax NEVER sees all -inf!)
//   - Unmasked ref tokens (m_lat < 0.5): 0.0
//   - Masked ref tokens (m_lat >= 0.5): -1e9f (suppresses attention to removed object!)
mx::array buildCleanPlateAttnKeyBias(const mx::array& mask_tile_11fhw, int n_target) {
  mx::array flat = mx::reshape(mx::astype(mask_tile_11fhw, mx::float32), {-1});
  const int n_ref = flat.shape(0);
  mx::array ref_bias = mx::where(
      mx::greater_equal(flat, mx::array(0.5f, mx::float32)),
      mx::array(-1e9f, mx::float32),
      mx::array(0.0f, mx::float32));
  mx::array tgt_bias = mx::zeros({n_target}, mx::float32);
  mx::array full = mx::astype(mx::concatenate({tgt_bias, ref_bias}, 0), mx::bfloat16);
  full = mx::reshape(full, {1, 1, 1, n_target + n_ref});
  mx::eval(full);
  return full;
}

}  // namespace

std::vector<MultiDiffTile> planMultiDiffusionTiles(int latent_h, int latent_w, int ref_s_scale) {
  if (latent_h <= 0 || latent_w <= 0) {
    throw std::invalid_argument("planMultiDiffusionTiles requires positive latent dimensions");
  }
  const int align = std::max(1, ref_s_scale);
  const int pad_h = latent_h * 32;
  const int pad_w = latent_w * 32;
  if (static_cast<int64_t>(pad_h) * pad_w <= 2200000LL && pad_h <= 2048 && pad_w <= 2048) {
    MultiDiffTile single;
    single.y0 = 0;
    single.y1 = latent_h;
    single.x0 = 0;
    single.x1 = latent_w;
    single.touch_top = single.touch_bottom = single.touch_left = single.touch_right = true;
    return {single};
  }

  int tile_h = std::min(latent_h, 64);
  int tile_w = std::min(latent_w, 64);
  if (tile_h * tile_w > 2048) {
    const double aspect = static_cast<double>(latent_w) / static_cast<double>(latent_h);
    tile_h = std::clamp(static_cast<int>(std::floor(std::sqrt(2048.0 / aspect))), 16, std::min(latent_h, 64));
    tile_w = std::clamp(2048 / tile_h, 16, std::min(latent_w, 64));
    while (tile_h * tile_w > 2048 && (tile_h > 16 || tile_w > 16)) {
      if (tile_w >= tile_h && tile_w > 16) --tile_w;
      else if (tile_h > 16) --tile_h;
    }
  }
  if (align > 1) {
    if (tile_h < latent_h) tile_h = std::max(align, (tile_h / align) * align);
    if (tile_w < latent_w) tile_w = std::max(align, (tile_w / align) * align);
  }

  auto planAlignedStarts = [&](int total, int tile) -> std::vector<int> {
    if (align <= 1 || total <= tile) return planAxisTileStarts(total, tile);
    auto raw = planAxisTileStarts(total / align, tile / align);
    for (int& s : raw) s *= align;
    return raw;
  };
  auto ys = planAlignedStarts(latent_h, tile_h);
  auto xs = planAlignedStarts(latent_w, tile_w);

  std::vector<MultiDiffTile> tiles;
  tiles.reserve(ys.size() * xs.size());
  for (size_t yi = 0; yi < ys.size(); ++yi) {
    for (size_t xi = 0; xi < xs.size(); ++xi) {
      MultiDiffTile t;
      t.y0 = ys[yi];
      t.y1 = std::min(latent_h, t.y0 + tile_h);
      t.x0 = xs[xi];
      t.x1 = std::min(latent_w, t.x0 + tile_w);
      t.touch_top = (yi == 0);
      t.touch_bottom = (yi + 1 == ys.size());
      t.touch_left = (xi == 0);
      t.touch_right = (xi + 1 == xs.size());
      tiles.push_back(t);
    }
  }
  return tiles;
}

std::vector<float> buildZeroCliffTileWeights1D(int len, bool touch_lo, bool touch_hi, int ov_lo, int ov_hi) {
  std::vector<float> w(static_cast<size_t>(len), 1.0f);
  if (len <= 1) return w;
  if (!touch_lo && ov_lo > 0) {
    const int span = std::min(ov_lo, len);
    if (span > 1) {
      for (int k = 0; k < span; ++k) {
        float u = static_cast<float>(k) / static_cast<float>(span);
        w[static_cast<size_t>(k)] = std::min(w[static_cast<size_t>(k)], 0.5f * (1.0f - std::cos(kPi * u)));
      }
    }
  }
  if (!touch_hi && ov_hi > 0) {
    const int span = std::min(ov_hi, len);
    if (span > 1) {
      for (int k = 0; k < span; ++k) {
        float u = static_cast<float>(k) / static_cast<float>(span);
        const size_t idx = static_cast<size_t>(len - 1 - k);
        w[idx] = std::min(w[idx], 0.5f * (1.0f - std::cos(kPi * u)));
      }
    }
  }
  return w;
}

std::pair<mx::array, mx::array> computeVideoRopeCosSin(
    int latent_f,
    int latent_h,
    int latent_w,
    float frame_rate,
    float spatial_scale,
    float temporal_scale) {
  if (latent_f <= 0 || latent_h <= 0 || latent_w <= 0 || !(frame_rate > 0.0f)) {
    throw std::invalid_argument("computeVideoRopeCosSin requires positive dimensions and frame_rate");
  }
  constexpr int kInnerDim = 4096;
  constexpr int kNumPosDims = 3;
  constexpr int kNumFreqs = kInnerDim / (2 * kNumPosDims);       // 682
  constexpr int kHalfDim = kInnerDim / 2;                        // 2048
  constexpr int kPadSize = kHalfDim - kNumFreqs * kNumPosDims;   // 2
  constexpr double kTheta = 10000.0;
  constexpr float kMaxPos[3] = {20.0f, 2048.0f, 2048.0f};

  std::vector<float> freq_indices(kNumFreqs);
  for (int j = 0; j < kNumFreqs; ++j) {
    double t = static_cast<double>(j) / static_cast<double>(kNumFreqs - 1);
    freq_indices[j] = static_cast<float>(std::pow(kTheta, t) * (static_cast<double>(kPi) / 2.0));
  }

  std::vector<float> f_mids(latent_f);
  for (int i = 0; i < latent_f; ++i) {
    float s = std::max(0.0f, static_cast<float>(i * 8 + 1 - 8));
    float e = std::max(0.0f, static_cast<float>((i + 1) * 8 + 1 - 8));
    f_mids[i] = ((s + e) * 0.5f / frame_rate) * temporal_scale;
  }
  std::vector<float> h_mids(latent_h);
  for (int y = 0; y < latent_h; ++y) h_mids[y] = (static_cast<float>(y) * 32.0f + 16.0f) * spatial_scale;
  std::vector<float> w_mids(latent_w);
  for (int x = 0; x < latent_w; ++x) w_mids[x] = (static_cast<float>(x) * 32.0f + 16.0f) * spatial_scale;

  const int n_tok = latent_f * latent_h * latent_w;
  std::vector<float> cos_buf(static_cast<size_t>(n_tok) * kHalfDim);
  std::vector<float> sin_buf(static_cast<size_t>(n_tok) * kHalfDim);

  size_t tok = 0;
  for (int f = 0; f < latent_f; ++f) {
    const float pt = (f_mids[f] / kMaxPos[0]) * 2.0f - 1.0f;
    for (int y = 0; y < latent_h; ++y) {
      const float ph = (h_mids[y] / kMaxPos[1]) * 2.0f - 1.0f;
      for (int x = 0; x < latent_w; ++x) {
        const float pw = (w_mids[x] / kMaxPos[2]) * 2.0f - 1.0f;
        float* c_row = cos_buf.data() + tok * kHalfDim;
        float* s_row = sin_buf.data() + tok * kHalfDim;
        for (int p = 0; p < kPadSize; ++p) {
          c_row[p] = 1.0f;
          s_row[p] = 0.0f;
        }
        for (int j = 0; j < kNumFreqs; ++j) {
          const float fi = freq_indices[j];
          const int base = kPadSize + j * 3;
          c_row[base + 0] = std::cos(fi * pt);
          s_row[base + 0] = std::sin(fi * pt);
          c_row[base + 1] = std::cos(fi * ph);
          s_row[base + 1] = std::sin(fi * ph);
          c_row[base + 2] = std::cos(fi * pw);
          s_row[base + 2] = std::sin(fi * pw);
        }
        ++tok;
      }
    }
  }

  mx::array cos_arr(cos_buf.data(), {n_tok, 32, 64}, mx::float32);
  mx::array sin_arr(sin_buf.data(), {n_tok, 32, 64}, mx::float32);
  mx::eval({cos_arr, sin_arr});
  return {cos_arr, sin_arr};
}

mx::array computeTimestepEmbeddingFp32(const mx::array& t_scaled, int dim) {
  const int half = dim / 2;
  mx::array idx = mx::arange(0, half, mx::float32);
  mx::array exponent = mx::multiply(
      mx::array(-std::log(10000.0f) / static_cast<float>(half), mx::float32), idx);
  mx::array freqs = mx::exp(exponent);
  mx::array t_col = mx::expand_dims(mx::astype(t_scaled, mx::float32), -1);
  mx::array args = mx::multiply(t_col, mx::expand_dims(freqs, 0));
  return mx::concatenate({mx::cos(args), mx::sin(args)}, -1);
}

std::pair<mx::array, mx::array> VfxVideoDit::runAdaLnFp32(
    const AdaLnWeights& adaln,
    const mx::array& t_emb_fp32) {
  mx::array h = siluFp32(linearFp32(adaln.emb_linear1, t_emb_fp32));
  mx::array embedded = linearFp32(adaln.emb_linear2, h);
  mx::array params = linearFp32(adaln.linear, siluFp32(embedded));
  return {mx::astype(params, mx::bfloat16), mx::astype(embedded, mx::bfloat16)};
}

VfxVideoDit::TextKvCache VfxVideoDit::precomputeTextKvForStep(
    const mx::array& video_text_bf16,
    float sigma) const {
  const float ts_arr[1] = {sigma * 1000.0f};
  mx::array t_emb_sigma = computeTimestepEmbeddingFp32(mx::array(ts_arr, {1}, mx::float32), 256);
  auto [prompt_params_flat, _unused] = runAdaLnFp32(weights_.prompt_adaln_single, t_emb_sigma);
  mx::array prompt_params = mx::reshape(prompt_params_flat, {2, 4096});

  const int num_blocks = static_cast<int>(weights_.blocks.size());
  TextKvCache cache;
  cache.k.reserve(num_blocks);
  cache.v.reserve(num_blocks);

  for (int b = 0; b < num_blocks; ++b) {
    const DitBlockWeights& blk = weights_.blocks[b];
    mx::array vp = mx::add(prompt_params, blk.prompt_scale_shift_table);
    mx::array vp_shift = mx::slice(vp, {0, 0}, {1, 4096});
    mx::array vp_scale = mx::slice(vp, {1, 0}, {2, 4096});
    mx::array text_scaled = fusedDitPromptModulateMetal(video_text_bf16, vp_shift, vp_scale);
    mx::array kv_raw = blk.attn2_kv.forward(text_scaled, /*add_bias=*/false);
    auto [k, v] = fusedDitAttn2KvNorm(kv_raw, blk.attn2_kv_bias, blk.attn2_k_norm);
    cache.k.push_back(std::move(k));
    cache.v.push_back(std::move(v));
  }
  std::vector<mx::array> all;
  all.reserve(num_blocks * 2);
  for (int b = 0; b < num_blocks; ++b) {
    all.push_back(cache.k[b]);
    all.push_back(cache.v[b]);
  }
  mx::eval(all);
  return cache;
}

mx::array VfxVideoDit::forwardVelocity(
    const mx::array& target_tokens,
    const mx::array& ref_tokens,
    float sigma,
    int tokens_per_frame,
    const mx::array& video_text_bf16,
    const mx::array& cos_tgt,
    const mx::array& sin_tgt,
    const mx::array& cos_ref,
    const mx::array& sin_ref,
    const TextKvCache* precomputed_text_kv,
    const std::optional<mx::array>& attn1_key_bias) const {
  if (!loaded()) {
    throw std::runtime_error("VfxVideoDit weights are not loaded");
  }
  const int n_target = target_tokens.shape(0);
  const int n_ref = ref_tokens.shape(0);
  if (n_target <= 0 || n_ref <= 0 || tokens_per_frame <= 0 || tokens_per_frame > n_target) {
    throw std::invalid_argument("VfxVideoDit::forwardVelocity requires valid target, ref, and tokens_per_frame counts");
  }
  const int n_total = n_target + n_ref;
  const int eval_every = (n_total > 32000) ? 1 : ((n_total > 16000) ? 2 : 6);

  mx::array x_in = mx::concatenate(
      {mx::astype(target_tokens, mx::bfloat16), mx::astype(ref_tokens, mx::bfloat16)}, 0);
  mx::array hidden = weights_.patchify_proj.forward(x_in, true);

  // LTX-2.5 keyframes_abs_pos_embedding: added ONLY to target's first latent frame [0, lh*lw),
  // matching ltx-core-mlx first_latent_frame_keyframes_mask, LTXAlphaGen, and LTXSDR2HDR!
  {
    mx::array first_frame = mx::slice(hidden, {0, 0}, {tokens_per_frame, 4096});
    mx::array rest = mx::slice(hidden, {tokens_per_frame, 0}, {n_total, 4096});
    first_frame = mx::add(first_frame, weights_.keyframes_abs_pos_embedding);
    hidden = mx::concatenate({first_frame, rest}, 0);
  }

  // Mode 0 = sigma (target), Mode 1 = 0.0 (reference), computed strictly in FP32
  const float two_ts[2] = {sigma * 1000.0f, 0.0f};
  mx::array t_emb_2 = computeTimestepEmbeddingFp32(mx::array(two_ts, {2}, mx::float32), 256);
  auto [adaln_params_2_flat, embedded_ts_2] = runAdaLnFp32(weights_.adaln_single, t_emb_2);
  mx::array adaln_params_2 = mx::reshape(adaln_params_2_flat, {2, 9, 4096});
  mx::array embedded_ts_target = mx::slice(embedded_ts_2, {0, 0}, {1, 4096});

  mx::array prompt_params{0.0f};
  if (!precomputed_text_kv) {
    mx::array t_emb_sigma = mx::slice(t_emb_2, {0, 0}, {1, 256});
    auto [prompt_params_flat, _unused] = runAdaLnFp32(weights_.prompt_adaln_single, t_emb_sigma);
    prompt_params = mx::reshape(prompt_params_flat, {2, 4096});
  }

  const float sdpa_scale = 1.0f / std::sqrt(128.0f);
  const int num_blocks = static_cast<int>(weights_.blocks.size());
  const std::string attn1_mask_mode = attn1_key_bias.has_value() ? "array" : "";

  for (int b = 0; b < num_blocks; ++b) {
    const DitBlockWeights& blk = weights_.blocks[b];
    mx::array p = mx::add(adaln_params_2, mx::expand_dims(blk.scale_shift_table, 0));
    auto getMode = [&](int idx) -> mx::array {
      return mx::squeeze(mx::slice(p, {0, idx, 0}, {2, idx + 1, 4096}), 1);
    };

    // --- 1. Video Bidirectional Self-Attention (with optional 80 KB Clean-Plate key mask!) ---
    {
      mx::array normed = fusedAdalnRmsNorm2Mode(
          hidden, getMode(0), getMode(1), static_cast<uint32_t>(n_target));
      mx::array qkvg_raw = blk.attn1_qkvg.forward(normed, /*add_bias=*/false);
      auto [q, k, v, gate_logits] = fusedDitAttn1QkvgNormRope(
          qkvg_raw, blk.attn1_qkvg_bias, blk.attn1_q_norm, blk.attn1_k_norm,
          cos_tgt, sin_tgt, cos_ref, sin_ref, static_cast<uint32_t>(n_target));
      mx::array sdpa_out = mx::fast::scaled_dot_product_attention(
          q, k, v, sdpa_scale, /*window_size=*/-1, attn1_mask_mode, attn1_key_bias);
      mx::array gated = fusedSdpaGateTranspose(sdpa_out, gate_logits);
      mx::array sa_out = blk.attn1_out.forward(gated, /*add_bias=*/true);
      hidden = fusedResidualGate2Mode(
          hidden, sa_out, getMode(2), static_cast<uint32_t>(n_target));
    }

    // --- 2. Video Prompt Cross-Attention ---
    {
      mx::array normed = fusedAdalnRmsNorm2Mode(
          hidden, getMode(6), getMode(7), static_cast<uint32_t>(n_target));
      mx::array qg_raw = blk.attn2_qg.forward(normed, /*add_bias=*/false);
      auto [q, gate_logits] = fusedDitAttn2QgNorm(qg_raw, blk.attn2_qg_bias, blk.attn2_q_norm);

      mx::array sdpa_out{0.0f};
      if (precomputed_text_kv) {
        sdpa_out = mx::fast::scaled_dot_product_attention(
            q, precomputed_text_kv->k[b], precomputed_text_kv->v[b],
            sdpa_scale, /*window_size=*/-1, "", std::nullopt);
      } else {
        mx::array vp = mx::add(prompt_params, blk.prompt_scale_shift_table);
        mx::array vp_shift = mx::slice(vp, {0, 0}, {1, 4096});
        mx::array vp_scale = mx::slice(vp, {1, 0}, {2, 4096});
        mx::array text_scaled = fusedDitPromptModulateMetal(video_text_bf16, vp_shift, vp_scale);
        mx::array kv_raw = blk.attn2_kv.forward(text_scaled, /*add_bias=*/false);
        auto [k, v] = fusedDitAttn2KvNorm(kv_raw, blk.attn2_kv_bias, blk.attn2_k_norm);
        sdpa_out = mx::fast::scaled_dot_product_attention(
            q, k, v, sdpa_scale, /*window_size=*/-1, "", std::nullopt);
      }
      mx::array gated = fusedSdpaGateTranspose(sdpa_out, gate_logits);
      mx::array ca_out = blk.attn2_out.forward(gated, /*add_bias=*/true);
      hidden = fusedResidualGate2Mode(
          hidden, ca_out, getMode(8), static_cast<uint32_t>(n_target));
    }

    // --- 3. Video Feed-Forward ---
    {
      mx::array normed = fusedAdalnRmsNorm2Mode(
          hidden, getMode(3), getMode(4), static_cast<uint32_t>(n_target));
      mx::array ff_h = geluTanh(blk.ff_proj_in.forward(normed, /*add_bias=*/false));
      mx::array ff_out = blk.ff_proj_out.forward(ff_h, /*add_bias=*/false);
      hidden = fusedResidualGate2Mode(
          hidden, ff_out, getMode(5), static_cast<uint32_t>(n_target));
    }

    if ((b + 1) % eval_every == 0 && (b + 1) < num_blocks) {
      mx::eval(hidden);
    }
  }

  // Output block: target tokens ONLY
  mx::array out_ss = mx::add(weights_.scale_shift_table, embedded_ts_target);
  mx::array out_shift = mx::slice(out_ss, {0, 0}, {1, 4096});
  mx::array out_scale = mx::slice(out_ss, {1, 0}, {2, 4096});
  mx::array normed_out = fusedDitFinalNormAdalnMetal(
      hidden, out_shift, out_scale, static_cast<uint32_t>(n_target));
  mx::array vel = weights_.proj_out.forward(normed_out, /*add_bias=*/true);
  mx::eval(vel);
  return vel;
}

std::pair<mx::array, bool> VfxVideoDit::denoise(
    const mx::array& ref_latent,
    const mx::array& video_text,
    const std::vector<float>& sigmas,
    float fps,
    uint64_t seed,
    int target_latent_f,
    int target_latent_h,
    int target_latent_w,
    const CleanPlateLatentControls* cp_ctrl,
    const std::function<void(int, int)>& on_step) const {
  if (ref_latent.ndim() != 5 || ref_latent.shape(0) != 1 || ref_latent.shape(1) != 128) {
    throw std::invalid_argument("VfxVideoDit::denoise expects (1, 128, F, H, W) ref_latent");
  }
  if (sigmas.size() < 2) {
    throw std::invalid_argument("sigmas schedule must have at least 2 entries");
  }
  for (float s : sigmas) {
    if (!std::isfinite(s) || s < 0.0f) {
      throw std::invalid_argument("sigmas schedule contains non-finite or negative value");
    }
  }

  const float cond_fps = std::min((fps > 0.0f && std::isfinite(fps)) ? fps : 24.0f, 30.0f);
  const int ref_f = ref_latent.shape(2);
  const int ref_h = ref_latent.shape(3);
  const int ref_w = ref_latent.shape(4);
  const int lf = (target_latent_f > 0) ? target_latent_f : ref_f;
  const int lh = (target_latent_h > 0) ? target_latent_h : ref_h;
  const int lw = (target_latent_w > 0) ? target_latent_w : ref_w;

  const int ref_s_scale = weights_.lora_meta.reference_downscale_factor;
  const int ref_t_scale = weights_.lora_meta.reference_temporal_scale_factor;
  if (ref_s_scale != 1 && (ref_h * ref_s_scale != lh || ref_w * ref_s_scale != lw)) {
    throw std::invalid_argument(
        "ref_latent spatial grid does not match target grid / reference_downscale_factor");
  }

  const bool cp_active = (cp_ctrl && cp_ctrl->active);
  const mx::array text_2d = (video_text.ndim() == 3) ? mx::squeeze(video_text, 0) : video_text;
  const mx::array text_bf16 = mx::astype(text_2d, mx::bfloat16);

  const auto tiles = planMultiDiffusionTiles(lh, lw, ref_s_scale);
  const bool use_multidiff = (tiles.size() > 1);
  const int num_steps = static_cast<int>(sigmas.size()) - 1;

  // --- Untiled Native-Resolution Fast Path ---
  if (!use_multidiff) {
    const int n_target = lf * lh * lw;
    const int n_ref = ref_f * ref_h * ref_w;
    mx::array ref_tokens = mx::reshape(
        mx::transpose(mx::astype(ref_latent, mx::bfloat16), {0, 2, 3, 4, 1}),
        {n_ref, 128});

    // Save exact initial noise eps_0 for same-noise Rectified-Flow RePaint!
    mx::array eps_0_fp32 = mx::random::normal(
        {n_target, 128}, mx::float32, 0.0f, 1.0f, mx::random::key(seed));
    mx::array target = (sigmas[0] == 1.0f || n_ref != n_target)
                           ? mx::astype(eps_0_fp32, mx::bfloat16)
                           : mx::astype(
                                 mx::add(
                                     mx::multiply(eps_0_fp32, mx::array(sigmas[0], mx::float32)),
                                     mx::multiply(
                                         mx::astype(ref_tokens, mx::float32),
                                         mx::array(1.0f - sigmas[0], mx::float32))),
                                 mx::bfloat16);
    mx::array eps_0_grid{0.0f};
    if (cp_active) {
      eps_0_grid = mx::transpose(mx::reshape(mx::astype(eps_0_fp32, mx::bfloat16), {1, lf, lh, lw, 128}), {0, 4, 1, 2, 3});
      mx::eval({ref_tokens, target, eps_0_grid});
    } else {
      mx::eval({ref_tokens, target});
    }
    eps_0_fp32 = mx::array(0.0f);

    auto [cos_tgt, sin_tgt] = computeVideoRopeCosSin(lf, lh, lw, cond_fps, 1.0f, 1.0f);
    mx::array cos_ref = cos_tgt;
    mx::array sin_ref = sin_tgt;
    if (ref_f != lf || ref_h != lh || ref_w != lw || ref_s_scale != 1 || ref_t_scale != 1) {
      auto [cr, sr] = computeVideoRopeCosSin(
          ref_f, ref_h, ref_w, cond_fps,
          static_cast<float>(ref_s_scale), static_cast<float>(ref_t_scale));
      cos_ref = std::move(cr);
      sin_ref = std::move(sr);
    }

    std::optional<mx::array> attn1_key_bias;
    if (cp_active && n_ref == n_target) {
      attn1_key_bias = buildCleanPlateAttnKeyBias(cp_ctrl->latent_mask, n_target);
    }

    for (int i = 0; i < num_steps; ++i) {
      const float sigma = sigmas[i];
      const float sigma_next = sigmas[i + 1];
      mx::array vel = forwardVelocity(
          target, ref_tokens, sigma, lh * lw, text_bf16, cos_tgt, sin_tgt, cos_ref, sin_ref, nullptr, attn1_key_bias);
      target = eulerStepUpdate(target, vel, sigma_next - sigma);

      // Clean-Plate same-noise Rectified-Flow RePaint strictly gated on sigma_next > 0.35!
      // Final step (0.421875 -> 0.0) ALWAYS runs unlocked to heal latent seams.
      if (cp_active && sigma_next > 0.35f) {
        mx::array tgt_bcfhw = mx::transpose(mx::reshape(target, {1, lf, lh, lw, 128}), {0, 4, 1, 2, 3});
        mx::array blended = fusedRePaintLatentBlendMetal(
            tgt_bcfhw, cp_ctrl->bg_latent, eps_0_grid, cp_ctrl->latent_mask, sigma_next);
        target = mx::reshape(mx::transpose(blended, {0, 2, 3, 4, 1}), {n_target, 128});
      }
      mx::eval(target);
      if (on_step) on_step(i + 1, num_steps);
    }

    mx::array out_latent = mx::transpose(mx::reshape(target, {1, lf, lh, lw, 128}), {0, 4, 1, 2, 3});
    mx::eval(out_latent);
    return {out_latent, false};
  }

  // --- MultiDiffusion Per-Step Spatial Tiled Fusion Path (4K / 6K / 8K / Ultrawide) ---
  mx::array ref_grid = mx::transpose(mx::astype(ref_latent, mx::bfloat16), {0, 2, 3, 4, 1});
  mx::array eps_0_fp32 = mx::random::normal(
      {1, lf, lh, lw, 128}, mx::float32, 0.0f, 1.0f, mx::random::key(seed));
  mx::array target_grid =
      (sigmas[0] == 1.0f || ref_h != lh || ref_w != lw || ref_f != lf)
          ? mx::astype(eps_0_fp32, mx::bfloat16)
          : mx::astype(
                mx::add(
                    mx::multiply(eps_0_fp32, mx::array(sigmas[0], mx::float32)),
                    mx::multiply(
                        mx::astype(ref_grid, mx::float32),
                        mx::array(1.0f - sigmas[0], mx::float32))),
                mx::bfloat16);
  mx::array eps_0_bcfhw{0.0f};
  if (cp_active) {
    eps_0_bcfhw = mx::transpose(mx::astype(eps_0_fp32, mx::bfloat16), {0, 4, 1, 2, 3});
    mx::eval({ref_grid, target_grid, eps_0_bcfhw});
  } else {
    mx::eval({ref_grid, target_grid});
  }
  eps_0_fp32 = mx::array(0.0f);

  struct PreparedTile {
    MultiDiffTile box;
    mx::array mask_2d{0.0f};
    mx::array cos_tgt{0.0f};
    mx::array sin_tgt{0.0f};
    mx::array cos_ref{0.0f};
    mx::array sin_ref{0.0f};
    std::optional<mx::array> attn1_key_bias;
  };
  std::vector<PreparedTile> prepared;
  prepared.reserve(tiles.size());

  for (size_t ti = 0; ti < tiles.size(); ++ti) {
    const auto& tb = tiles[ti];
    const int th = tb.y1 - tb.y0;
    const int tw = tb.x1 - tb.x0;
    int ov_top = 0, ov_bot = 0, ov_left = 0, ov_right = 0;
    for (size_t tj = 0; tj < tiles.size(); ++tj) {
      if (ti == tj) continue;
      const auto& nb = tiles[tj];
      if (nb.x0 == tb.x0 && nb.x1 == tb.x1) {
        if (nb.y0 < tb.y0 && nb.y1 > tb.y0) ov_top = std::max(ov_top, nb.y1 - tb.y0);
        if (nb.y0 < tb.y1 && nb.y1 > tb.y1) ov_bot = std::max(ov_bot, tb.y1 - nb.y0);
      }
      if (nb.y0 == tb.y0 && nb.y1 == tb.y1) {
        if (nb.x0 < tb.x0 && nb.x1 > tb.x0) ov_left = std::max(ov_left, nb.x1 - tb.x0);
        if (nb.x0 < tb.x1 && nb.x1 > tb.x1) ov_right = std::max(ov_right, tb.x1 - nb.x0);
      }
    }
    auto wy = buildZeroCliffTileWeights1D(th, tb.touch_top, tb.touch_bottom, ov_top, ov_bot);
    auto wx = buildZeroCliffTileWeights1D(tw, tb.touch_left, tb.touch_right, ov_left, ov_right);
    std::vector<float> m2d(static_cast<size_t>(th) * tw);
    for (int r = 0; r < th; ++r) {
      for (int c = 0; c < tw; ++c) m2d[static_cast<size_t>(r) * tw + c] = wy[r] * wx[c];
    }
    PreparedTile pt;
    pt.box = tb;
    pt.mask_2d = mx::array(m2d.data(), {1, 1, th, tw, 1}, mx::float32);

    const int r_th = std::max(1, th / ref_s_scale);
    const int r_tw = std::max(1, tw / ref_s_scale);
    bool reused = false;
    for (const auto& prev : prepared) {
      if ((prev.box.y1 - prev.box.y0) == th && (prev.box.x1 - prev.box.x0) == tw) {
        pt.cos_tgt = prev.cos_tgt;
        pt.sin_tgt = prev.sin_tgt;
        pt.cos_ref = prev.cos_ref;
        pt.sin_ref = prev.sin_ref;
        reused = true;
        break;
      }
    }
    if (!reused) {
      auto [ct, st] = computeVideoRopeCosSin(lf, th, tw, cond_fps, 1.0f, 1.0f);
      pt.cos_tgt = ct;
      pt.sin_tgt = st;
      if (ref_s_scale == 1 && ref_t_scale == 1 && ref_f == lf) {
        pt.cos_ref = std::move(ct);
        pt.sin_ref = std::move(st);
      } else {
        auto [cr, sr] = computeVideoRopeCosSin(
            ref_f, r_th, r_tw, cond_fps,
            static_cast<float>(ref_s_scale), static_cast<float>(ref_t_scale));
        pt.cos_ref = std::move(cr);
        pt.sin_ref = std::move(sr);
      }
    }
    if (cp_active && ref_s_scale == 1 && ref_f == lf) {
      mx::array m_tile = mx::slice(cp_ctrl->latent_mask, {0, 0, 0, tb.y0, tb.x0}, {1, 1, lf, tb.y1, tb.x1});
      pt.attn1_key_bias = buildCleanPlateAttnKeyBias(m_tile, lf * th * tw);
    }
    mx::eval(pt.mask_2d);
    prepared.push_back(std::move(pt));
  }

  for (int i = 0; i < num_steps; ++i) {
    const float sigma = sigmas[i];
    const float sigma_next = sigmas[i + 1];

    TextKvCache text_kv = precomputeTextKvForStep(text_bf16, sigma);

    mx::array vel_acc = mx::zeros({1, lf, lh, lw, 128}, mx::float32);
    mx::array wgt_acc = mx::zeros({1, 1, lh, lw, 1}, mx::float32);

    for (const auto& pt : prepared) {
      const auto& tb = pt.box;
      const int th = tb.y1 - tb.y0;
      const int tw = tb.x1 - tb.x0;
      const int n_tile = lf * th * tw;

      const int ry0 = tb.y0 / ref_s_scale;
      const int ry1 = std::min(ref_h, ry0 + std::max(1, th / ref_s_scale));
      const int rx0 = tb.x0 / ref_s_scale;
      const int rx1 = std::min(ref_w, rx0 + std::max(1, tw / ref_s_scale));
      const int n_rtile = ref_f * (ry1 - ry0) * (rx1 - rx0);

      mx::array t_sub = mx::reshape(
          mx::slice(target_grid, {0, 0, tb.y0, tb.x0, 0}, {1, lf, tb.y1, tb.x1, 128}),
          {n_tile, 128});
      mx::array r_sub = mx::reshape(
          mx::slice(ref_grid, {0, 0, ry0, rx0, 0}, {1, ref_f, ry1, rx1, 128}),
          {n_rtile, 128});

      mx::array v_tile = forwardVelocity(
          t_sub, r_sub, sigma, th * tw, text_bf16, pt.cos_tgt, pt.sin_tgt, pt.cos_ref, pt.sin_ref,
          &text_kv, pt.attn1_key_bias);
      mx::array v_grid = mx::reshape(mx::astype(v_tile, mx::float32), {1, lf, th, tw, 128});

      mx::array cur_v = mx::slice(vel_acc, {0, 0, tb.y0, tb.x0, 0}, {1, lf, tb.y1, tb.x1, 128});
      mx::array new_v = mx::add(cur_v, mx::multiply(v_grid, pt.mask_2d));
      vel_acc = mx::slice_update(vel_acc, new_v, {0, 0, tb.y0, tb.x0, 0}, {1, lf, tb.y1, tb.x1, 128});

      mx::array cur_w = mx::slice(wgt_acc, {0, 0, tb.y0, tb.x0, 0}, {1, 1, tb.y1, tb.x1, 1});
      mx::array new_w = mx::add(cur_w, pt.mask_2d);
      wgt_acc = mx::slice_update(wgt_acc, new_w, {0, 0, tb.y0, tb.x0, 0}, {1, 1, tb.y1, tb.x1, 1});
      mx::eval({vel_acc, wgt_acc});
    }

    mx::array vel_global = mx::divide(vel_acc, mx::maximum(wgt_acc, mx::array(1e-6f, mx::float32)));
    target_grid = eulerStepUpdate(target_grid, vel_global, sigma_next - sigma);

    // Apply Clean-Plate same-noise RePaint globally on target_grid after MultiDiffusion tile fusion!
    if (cp_active && sigma_next > 0.35f) {
      mx::array tgt_bcfhw = mx::transpose(target_grid, {0, 4, 1, 2, 3});
      mx::array blended = fusedRePaintLatentBlendMetal(
          tgt_bcfhw, cp_ctrl->bg_latent, eps_0_bcfhw, cp_ctrl->latent_mask, sigma_next);
      target_grid = mx::transpose(blended, {0, 2, 3, 4, 1});
    }

    mx::eval(target_grid);
    mx::clear_cache();
    if (on_step) on_step(i + 1, num_steps);
  }

  mx::array out_latent = mx::transpose(target_grid, {0, 4, 1, 2, 3});
  mx::eval(out_latent);
  return {out_latent, true};
}

}  // namespace ltxvfx
