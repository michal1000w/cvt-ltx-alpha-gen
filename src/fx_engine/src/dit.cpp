#include "ltxfx/dit.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "ltxfx/metal_kernels.h"

namespace ltxfx {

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

mx::array siluFp32(const mx::array& x) {
  return mx::multiply(x, mx::sigmoid(x));
}

mx::array linearFp32(const LinearWeights& lw, const mx::array& x_fp32) {
  mx::array w = lw.quantized
                    ? mx::astype(mx::dequantize(lw.weight, *lw.scales, lw.biases, lw.group_size, lw.bits), mx::float32)
                    : mx::astype(lw.weight, mx::float32);
  mx::array y = mx::matmul(x_fp32, mx::transpose(w));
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

}  // namespace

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

StepScalars computeStepScalarsFp64(float sigma_f, float sigma_next_f, float eta_f) {
  const double sigma = static_cast<double>(sigma_f);
  const double sigma_next = static_cast<double>(sigma_next_f);
  const double eta = std::clamp(static_cast<double>(eta_f), 0.0, 1.0);

  StepScalars out;
  if (sigma_next <= 0.0 || sigma <= 1e-7) {
    out.c_x = 0.0f;
    out.c_x0 = 1.0f;
    out.c_noise = 0.0f;
    return out;
  }
  if (eta <= 0.0) {
    const double r = sigma_next / sigma;
    out.c_x = static_cast<float>(r);
    out.c_x0 = static_cast<float>(1.0 - r);
    out.c_noise = 0.0f;
    return out;
  }

  const double downstep_ratio = 1.0 + (sigma_next / sigma - 1.0) * eta;
  const double sigma_down = sigma_next * downstep_ratio;
  const double alpha_next = 1.0 - sigma_next;
  const double alpha_down = 1.0 - sigma_down;
  if (alpha_down <= 1e-9 || sigma_down < 0.0) {
    const double r = sigma_next / sigma;
    out.c_x = static_cast<float>(r);
    out.c_x0 = static_cast<float>(1.0 - r);
    out.c_noise = 0.0f;
    return out;
  }

  const double r = sigma_down / sigma;
  const double ar = alpha_next / alpha_down;
  const double renoise_sq = std::max(0.0, sigma_next * sigma_next - sigma_down * sigma_down * ar * ar);
  out.c_x = static_cast<float>(ar * r);
  out.c_x0 = static_cast<float>(ar * (1.0 - r));
  out.c_noise = static_cast<float>(std::sqrt(renoise_sq));
  return out;
}

std::vector<MultiDiffTile> planMultiDiffusionTiles(int latent_h, int latent_w) {
  if (latent_h <= 0 || latent_w <= 0) {
    throw std::invalid_argument("planMultiDiffusionTiles requires positive latent dimensions");
  }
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

  auto ys = planAxisTileStarts(latent_h, tile_h);
  auto xs = planAxisTileStarts(latent_w, tile_w);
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
    float scale_h,
    float scale_w,
    float offset_h,
    float offset_w) {
  if (latent_f <= 0 || latent_h <= 0 || latent_w <= 0 ||
      !(frame_rate > 0.0f) || !std::isfinite(frame_rate) ||
      !(scale_h > 0.0f) || !std::isfinite(scale_h) ||
      !(scale_w > 0.0f) || !std::isfinite(scale_w) ||
      !std::isfinite(offset_h) || !std::isfinite(offset_w)) {
    throw std::invalid_argument("computeVideoRopeCosSin requires positive finite dimensions, frame_rate, and scales");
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
    f_mids[i] = ((s + e) * 0.5f) / frame_rate;
  }
  std::vector<float> h_mids(latent_h);
  for (int y = 0; y < latent_h; ++y) {
    h_mids[y] = ((static_cast<float>(y) + 0.5f) * scale_h + offset_h) * 32.0f;
  }
  std::vector<float> w_mids(latent_w);
  for (int x = 0; x < latent_w; ++x) {
    w_mids[x] = ((static_cast<float>(x) + 0.5f) * scale_w + offset_w) * 32.0f;
  }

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

std::pair<mx::array, mx::array> FxVideoDit::runAdaLnFp32(
    const AdaLnWeights& adaln,
    const mx::array& t_emb_fp32) {
  mx::array h = siluFp32(linearFp32(adaln.emb_linear1, t_emb_fp32));
  mx::array embedded = linearFp32(adaln.emb_linear2, h);
  mx::array params = linearFp32(adaln.linear, siluFp32(embedded));
  return {mx::astype(params, mx::bfloat16), mx::astype(embedded, mx::bfloat16)};
}

FxVideoDit::TextKvCache FxVideoDit::precomputeTextKvForStep(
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

FxVideoDit::Stream FxVideoDit::beginStream(
    const mx::array& tokens_bf16,
    const mx::array& binary_mask_n_fp32,
    float sigma,
    int tokens_per_frame,
    const mx::array& video_text_bf16,
    const TextKvCache* precomputed_text_kv) const {
  if (!loaded()) {
    throw std::runtime_error("FxVideoDit weights are not loaded");
  }
  const int n_tokens = tokens_bf16.shape(0);
  if (n_tokens <= 0 || tokens_per_frame <= 0 || tokens_per_frame > n_tokens ||
      binary_mask_n_fp32.ndim() != 1 || binary_mask_n_fp32.shape(0) != n_tokens) {
    throw std::invalid_argument("FxVideoDit::forwardVelocity invalid token or mask shapes");
  }
  mx::array hidden = weights_.patchify_proj.forward(mx::astype(tokens_bf16, mx::bfloat16), true);

  // LTX-2.5 keyframes_abs_pos_embedding on first latent frame [0, lh*lw)
  {
    mx::array first_frame = mx::slice(hidden, {0, 0}, {tokens_per_frame, 4096});
    first_frame = mx::add(first_frame, weights_.keyframes_abs_pos_embedding);
    if (tokens_per_frame < n_tokens) {
      mx::array rest = mx::slice(hidden, {tokens_per_frame, 0}, {n_tokens, 4096});
      hidden = mx::concatenate({first_frame, rest}, 0);
    } else {
      hidden = first_frame;
    }
  }

  // Strictly 2 AdaLN modes in FP32: Mode 0 = sigma*1000 (denoise m=1), Mode 1 = 0.0 (preserved clean m=0)
  const float two_ts[2] = {sigma * 1000.0f, 0.0f};
  mx::array t_emb_2 = computeTimestepEmbeddingFp32(mx::array(two_ts, {2}, mx::float32), 256);
  auto [adaln_params_2_flat, embedded_ts_2] = runAdaLnFp32(weights_.adaln_single, t_emb_2);
  mx::array adaln_params_2 = mx::reshape(adaln_params_2_flat, {2, 9, 4096});
  mx::array embedded_ts_sigma = mx::slice(embedded_ts_2, {0, 0}, {1, 4096});

  mx::array prompt_params{0.0f};
  if (!precomputed_text_kv) {
    mx::array t_emb_sigma = mx::slice(t_emb_2, {0, 0}, {1, 256});
    auto [prompt_params_flat, _unused] = runAdaLnFp32(weights_.prompt_adaln_single, t_emb_sigma);
    prompt_params = mx::reshape(prompt_params_flat, {2, 4096});
  }

  return Stream{hidden, adaln_params_2, embedded_ts_sigma, prompt_params, video_text_bf16, precomputed_text_kv};
}

void FxVideoDit::runBlock(
    int b,
    Stream& s,
    const mx::array& mask,
    const mx::array& cos_rope,
    const mx::array& sin_rope,
    SharedSelfKv* shared) const {
  const float sdpa_scale = 1.0f / std::sqrt(128.0f);
  const DitBlockWeights& blk = weights_.blocks[b];
  mx::array p = mx::add(s.adaln, mx::expand_dims(blk.scale_shift_table, 0));
  auto getMode = [&](int idx) -> mx::array {
    return mx::squeeze(mx::slice(p, {0, idx, 0}, {2, idx + 1, 4096}), 1);
  };

  // 1. Single-Stream Bidirectional 3D Self-Attention (N tokens -> 4x less attention FLOPs than 2N!)
  {
    mx::array normed = fusedAdalnRmsNormPerTokenMask(s.hidden, getMode(0), getMode(1), mask);
    mx::array qkvg_raw = blk.attn1_qkvg.forward(normed, /*add_bias=*/false);
    auto [q, k, v, gate_logits] = fusedDitAttn1QkvgNormRopeSingle(
        qkvg_raw, blk.attn1_qkvg_bias, blk.attn1_q_norm, blk.attn1_k_norm, cos_rope, sin_rope);
    if (shared) {
      if (!shared->filled) {
        shared->k = k;
        shared->v = v;
        shared->filled = true;
      } else {
        k = mx::concatenate({k, shared->k}, 2);
        v = mx::concatenate({v, shared->v}, 2);
      }
    }
    mx::array sdpa_out = mx::fast::scaled_dot_product_attention(
        q, k, v, sdpa_scale, /*window_size=*/-1, "", std::nullopt);
    mx::array gated = fusedSdpaGateTranspose(sdpa_out, gate_logits);
    mx::array sa_out = blk.attn1_out.forward(gated, /*add_bias=*/true);
    s.hidden = fusedResidualGatePerTokenMask(s.hidden, sa_out, getMode(2), mask);
  }

  // 2. Prompt Cross-Attention
  {
    mx::array normed = fusedAdalnRmsNormPerTokenMask(s.hidden, getMode(6), getMode(7), mask);
    mx::array qg_raw = blk.attn2_qg.forward(normed, /*add_bias=*/false);
    auto [q, gate_logits] = fusedDitAttn2QgNorm(qg_raw, blk.attn2_qg_bias, blk.attn2_q_norm);

    mx::array sdpa_out{0.0f};
    if (s.text_kv) {
      sdpa_out = mx::fast::scaled_dot_product_attention(
          q, s.text_kv->k[b], s.text_kv->v[b],
          sdpa_scale, /*window_size=*/-1, "", std::nullopt);
    } else {
      mx::array vp = mx::add(s.prompt_params, blk.prompt_scale_shift_table);
      mx::array vp_shift = mx::slice(vp, {0, 0}, {1, 4096});
      mx::array vp_scale = mx::slice(vp, {1, 0}, {2, 4096});
      mx::array text_scaled = fusedDitPromptModulateMetal(s.text, vp_shift, vp_scale);
      mx::array kv_raw = blk.attn2_kv.forward(text_scaled, /*add_bias=*/false);
      auto [k, v] = fusedDitAttn2KvNorm(kv_raw, blk.attn2_kv_bias, blk.attn2_k_norm);
      sdpa_out = mx::fast::scaled_dot_product_attention(
          q, k, v, sdpa_scale, /*window_size=*/-1, "", std::nullopt);
    }
    mx::array gated = fusedSdpaGateTranspose(sdpa_out, gate_logits);
    mx::array ca_out = blk.attn2_out.forward(gated, /*add_bias=*/true);
    s.hidden = fusedResidualGatePerTokenMask(s.hidden, ca_out, getMode(8), mask);
  }

  // 3. Feed-Forward
  {
    mx::array normed = fusedAdalnRmsNormPerTokenMask(s.hidden, getMode(3), getMode(4), mask);
    mx::array ff_h = geluTanh(blk.ff_proj_in.forward(normed, /*add_bias=*/false));
    mx::array ff_out = blk.ff_proj_out.forward(ff_h, /*add_bias=*/false);
    s.hidden = fusedResidualGatePerTokenMask(s.hidden, ff_out, getMode(5), mask);
  }
}

mx::array FxVideoDit::finishStream(const Stream& s) const {
  const int n_tokens = s.hidden.shape(0);
  // Output block (for strictly binary mask, m=0 tokens are clamped back to clean_latent in step update)
  mx::array out_ss = mx::add(weights_.scale_shift_table, s.embedded_ts);
  mx::array out_shift = mx::slice(out_ss, {0, 0}, {1, 4096});
  mx::array out_scale = mx::slice(out_ss, {1, 0}, {2, 4096});
  mx::array normed_out = fusedDitFinalNormAdalnMetal(
      s.hidden, out_shift, out_scale, static_cast<uint32_t>(n_tokens));
  mx::array vel = weights_.proj_out.forward(normed_out, /*add_bias=*/true);
  mx::eval(vel);
  return vel;
}

mx::array FxVideoDit::forwardVelocity(
    const mx::array& tokens_bf16,
    const mx::array& binary_mask_n_fp32,
    float sigma,
    int tokens_per_frame,
    const mx::array& video_text_bf16,
    const mx::array& cos_rope,
    const mx::array& sin_rope,
    const TextKvCache* precomputed_text_kv) const {
  Stream s = beginStream(tokens_bf16, binary_mask_n_fp32, sigma, tokens_per_frame, video_text_bf16, precomputed_text_kv);
  const int n_tokens = tokens_bf16.shape(0);
  const int eval_every = (n_tokens > 32000) ? 1 : ((n_tokens > 16000) ? 2 : 6);
  const int num_blocks = static_cast<int>(weights_.blocks.size());
  for (int b = 0; b < num_blocks; ++b) {
    runBlock(b, s, binary_mask_n_fp32, cos_rope, sin_rope, nullptr);
    if ((b + 1) % eval_every == 0 && (b + 1) < num_blocks) {
      mx::eval(s.hidden);
    }
  }
  return finishStream(s);
}

std::vector<mx::array> FxVideoDit::forwardVelocityWithSource(
    const mx::array& source_tokens_bf16,
    const mx::array& target_tokens_bf16,
    const mx::array& target_index,
    const mx::array& reference_index,
    const mx::array& binary_mask_n_fp32,
    float sigma,
    int tokens_per_frame,
    const StreamText& source_text,
    const std::vector<StreamText>& target_texts,
    const mx::array& cos_rope,
    const mx::array& sin_rope,
    const CancelFn& is_cancelled) const {
  if (target_texts.empty() || source_tokens_bf16.shape(0) != target_tokens_bf16.shape(0)) {
    throw std::invalid_argument("forwardVelocityWithSource needs target texts and equally sized streams");
  }
  const int n_tokens = target_tokens_bf16.shape(0);
  const bool full_target = (target_index.shape(0) == n_tokens);
  const bool has_ref = (reference_index.size() > 0 && reference_index.shape(0) > 0);
  Stream src = beginStream(source_tokens_bf16, binary_mask_n_fp32, sigma, tokens_per_frame, *source_text.text, source_text.kv);
  std::vector<Stream> tgt;
  tgt.reserve(target_texts.size());
  for (const StreamText& tt : target_texts) {
    tgt.push_back(beginStream(target_tokens_bf16, binary_mask_n_fp32, sigma, tokens_per_frame, *tt.text, tt.kv));
    if (!full_target) tgt.back().hidden = mx::take(tgt.back().hidden, target_index, 0);
  }
  const mx::array t_mask = full_target ? binary_mask_n_fp32 : mx::take(binary_mask_n_fp32, target_index, 0);
  const mx::array t_cos = full_target ? cos_rope : mx::take(cos_rope, target_index, 0);
  const mx::array t_sin = full_target ? sin_rope : mx::take(sin_rope, target_index, 0);
  mx::eval({t_mask, t_cos, t_sin});
  const int eval_every = (n_tokens > 16000) ? 1 : 2;
  const int num_blocks = static_cast<int>(weights_.blocks.size());
  for (int b = 0; b < num_blocks; ++b) {
    // The source stream runs first; when reference_index is non-empty, its strictly disjoint K/V are shared with target streams.
    SharedSelfKv shared;
    runBlock(b, src, binary_mask_n_fp32, cos_rope, sin_rope, has_ref ? &shared : nullptr);
    if (has_ref && reference_index.shape(0) < n_tokens) {
      shared.k = mx::take(shared.k, reference_index, 2);
      shared.v = mx::take(shared.v, reference_index, 2);
    }
    for (Stream& s : tgt) runBlock(b, s, t_mask, t_cos, t_sin, has_ref ? &shared : nullptr);
    if ((b + 1) % eval_every == 0 && (b + 1) < num_blocks) {
      std::vector<mx::array> live{src.hidden};
      for (const Stream& s : tgt) live.push_back(s.hidden);
      mx::eval(live);
      if (is_cancelled && is_cancelled()) throw std::runtime_error("cancelled");
    }
  }
  std::vector<mx::array> out{finishStream(src)};
  for (const Stream& s : tgt) out.push_back(finishStream(s));
  return out;
}

std::pair<mx::array, bool> FxVideoDit::denoise(
    const mx::array& clean_latent,
    const mx::array& binary_mask_5d,
    const mx::array& video_text,
    const std::vector<float>& sigmas,
    float eta,
    float fps,
    uint64_t seed,
    const std::function<void(int, int)>& on_step,
    const CancelFn& is_cancelled,
    const mx::array* uncond_text,
    float guidance_scale,
    const mx::array* ref_latent_5d) const {
  if (clean_latent.ndim() != 5 || clean_latent.shape(0) != 1 || clean_latent.shape(1) != 128) {
    throw std::invalid_argument("FxVideoDit::denoise expects (1, 128, Lf, Lh, Lw) clean_latent");
  }
  if (binary_mask_5d.ndim() != 5 || binary_mask_5d.shape(0) != 1 || binary_mask_5d.shape(1) != 1 ||
      binary_mask_5d.shape(2) != clean_latent.shape(2) ||
      binary_mask_5d.shape(3) != clean_latent.shape(3) ||
      binary_mask_5d.shape(4) != clean_latent.shape(4)) {
    throw std::invalid_argument("FxVideoDit::denoise binary_mask_5d shape mismatch");
  }
  if (sigmas.size() < 2) {
    throw std::invalid_argument("sigmas schedule must have at least 2 entries");
  }
  for (size_t i = 0; i < sigmas.size(); ++i) {
    if (!std::isfinite(sigmas[i]) || sigmas[i] < 0.0f) {
      throw std::invalid_argument("sigmas schedule contains non-finite or negative value");
    }
    if (i + 1 < sigmas.size() && !(sigmas[i] > sigmas[i + 1])) {
      throw std::invalid_argument("sigmas schedule must be strictly decreasing");
    }
  }

  const float cond_fps = std::min((fps > 0.0f && std::isfinite(fps)) ? fps : 24.0f, 30.0f);
  const int lf = clean_latent.shape(2);
  const int lh = clean_latent.shape(3);
  const int lw = clean_latent.shape(4);
  const int n_tokens = lf * lh * lw;
  const int num_steps = static_cast<int>(sigmas.size()) - 1;
  const float eta_clamped = std::clamp(std::isfinite(eta) ? eta : 0.0f, 0.0f, 1.0f);

  const mx::array text_2d = (video_text.ndim() == 3) ? mx::squeeze(video_text, 0) : video_text;
  const mx::array text_bf16 = mx::astype(text_2d, mx::bfloat16);
  const bool has_uncond = (uncond_text != nullptr && uncond_text->ndim() >= 2);
  mx::array uncond_bf16 = has_uncond
                              ? mx::astype((uncond_text->ndim() == 3) ? mx::squeeze(*uncond_text, 0) : *uncond_text,
                                           mx::bfloat16)
                              : mx::array(0.0f);
  const float g_scale = (has_uncond && std::isfinite(guidance_scale) && guidance_scale > 1.01f)
                            ? std::clamp(guidance_scale, 1.0f, 8.0f)
                            : 1.0f;

  // Clean tokens: (N, 128) bf16, strictly binary mask: (N,) fp32 in {0.0f, 1.0f}
  mx::array clean_tokens = mx::reshape(
      mx::transpose(mx::astype(clean_latent, mx::bfloat16), {0, 2, 3, 4, 1}),
      {n_tokens, 128});
  mx::array mask_flat = mx::reshape(mx::astype(binary_mask_5d, mx::float32), {n_tokens});
  mask_flat = mx::where(
      mx::greater_equal(mask_flat, mx::array(0.5f, mx::float32)),
      mx::array(1.0f, mx::float32),
      mx::array(0.0f, mx::float32));

  // Initial latent state: x_0 = m * ((1 - s0)*clean + s0*eps_0) + (1 - m)*clean
  mx::array eps_0_fp32 = mx::random::normal(
      {n_tokens, 128}, mx::float32, 0.0f, 1.0f, mx::random::key(seed));
  mx::array clean_fp32 = mx::astype(clean_tokens, mx::float32);
  mx::array noised_fp32 = (sigmas[0] >= 1.0f)
                              ? eps_0_fp32
                              : mx::add(
                                    mx::multiply(eps_0_fp32, mx::array(sigmas[0], mx::float32)),
                                    mx::multiply(clean_fp32, mx::array(1.0f - sigmas[0], mx::float32)));
  mx::array m_col = mx::expand_dims(mask_flat, 1);
  mx::array x_tokens = mx::astype(
      mx::where(mx::greater_equal(m_col, mx::array(0.5f, mx::float32)), noised_fp32, clean_fp32),
      mx::bfloat16);
  mx::eval({clean_tokens, mask_flat, x_tokens});
  eps_0_fp32 = mx::array(0.0f);
  clean_fp32 = mx::array(0.0f);
  noised_fp32 = mx::array(0.0f);

  // Ancestral RNG stream matching ltx-pipelines-mlx samplers.py:202,252
  mx::array ancestral_key = mx::random::key(seed + 10000ULL);
  mx::array dummy_noise = mx::zeros({1}, mx::float32);
  mx::eval(dummy_noise);

  const auto tiles = planMultiDiffusionTiles(lh, lw);
  const bool use_multidiff = (tiles.size() > 1);
  const bool use_ref = (ref_latent_5d != nullptr && ref_latent_5d->ndim() == 5 &&
                        ref_latent_5d->shape(0) == 1 &&
                        ref_latent_5d->shape(1) == 128 && ref_latent_5d->shape(2) == lf &&
                        ref_latent_5d->shape(3) > 0 && ref_latent_5d->shape(4) > 0);

  if (!use_multidiff) {
    auto [cos_r, sin_r] = computeVideoRopeCosSin(lf, lh, lw, cond_fps);
    mx::array cos_use = cos_r;
    mx::array sin_use = sin_r;
    mx::array mask_use = mask_flat;
    mx::array ref_tokens{0.0f};
    if (use_ref) {
      const int rlh = ref_latent_5d->shape(3);
      const int rlw = ref_latent_5d->shape(4);
      const int n_ref = lf * rlh * rlw;
      ref_tokens = mx::reshape(
          mx::transpose(mx::astype(*ref_latent_5d, mx::bfloat16), {0, 2, 3, 4, 1}),
          {n_ref, 128});
      auto [cos_ref, sin_ref] = computeVideoRopeCosSin(
          lf, rlh, rlw, cond_fps,
          static_cast<float>(lh) / static_cast<float>(rlh),
          static_cast<float>(lw) / static_cast<float>(rlw));
      cos_use = mx::concatenate({cos_r, cos_ref}, 0);
      sin_use = mx::concatenate({sin_r, sin_ref}, 0);
      mask_use = mx::concatenate({mask_flat, mx::zeros({n_ref}, mx::float32)}, 0);
      mx::eval({ref_tokens, cos_use, sin_use, mask_use});
    }

    for (int i = 0; i < num_steps; ++i) {
      if (is_cancelled && is_cancelled()) {
        throw std::runtime_error("cancelled");
      }
      const float sigma = sigmas[i];
      const float sigma_next = sigmas[i + 1];
      const StepScalars sc = computeStepScalarsFp64(sigma, sigma_next, eta_clamped);

      mx::array x_in = use_ref ? mx::concatenate({x_tokens, ref_tokens}, 0) : x_tokens;
      mx::array vel = forwardVelocity(
          x_in, mask_use, sigma, lh * lw, text_bf16, cos_use, sin_use, nullptr);
      if (use_ref) vel = mx::slice(vel, {0, 0}, {n_tokens, 128});
      // Smart APG step gating: apply fused Metal APG on high/mid semantic steps (sigma >= 0.55f)
      // and always on step 0 when guidance > 1.01f (so low edit_strength still honors APG!).
      if (g_scale > 1.01f && (sigma >= 0.55f || i == 0)) {
        mx::array vel_u = forwardVelocity(
            x_in, mask_use, sigma, lh * lw, uncond_bf16, cos_use, sin_use, nullptr);
        if (use_ref) vel_u = mx::slice(vel_u, {0, 0}, {n_tokens, 128});
        vel = fusedApgGuidedVelocityMetal(vel, vel_u, g_scale, 0.25f, 2.2f);
        mx::eval(vel);
      }

      mx::array step_noise = dummy_noise;
      if (sc.c_noise > 0.0f) {
        auto keys = mx::random::split(ancestral_key, 2);
        ancestral_key = mx::slice(keys, {0, 0}, {1, 2});
        ancestral_key = mx::squeeze(ancestral_key, 0);
        mx::array step_key = mx::squeeze(mx::slice(keys, {1, 0}, {2, 2}), 0);
        step_noise = mx::random::normal({n_tokens, 128}, mx::float32, 0.0f, 1.0f, step_key);
      }

      x_tokens = fusedEulerAncestralMaskedStepMetal(
          x_tokens, vel, clean_tokens, mask_flat, step_noise,
          sigma, sc.c_x, sc.c_x0, sc.c_noise);
      mx::eval(x_tokens);
      if (on_step) on_step(i + 1, num_steps);
    }

    mx::array out_latent = mx::transpose(mx::reshape(x_tokens, {1, lf, lh, lw, 128}), {0, 4, 1, 2, 3});
    mx::eval(out_latent);
    return {out_latent, false};
  }

  // --- MultiDiffusion Per-Step Spatial Tiled Fusion Path (4K / 6K / 8K) ---
  mx::array x_grid = mx::reshape(x_tokens, {1, lf, lh, lw, 128});
  mx::array mask_grid = mx::reshape(mask_flat, {1, lf, lh, lw});
  mx::array ref_grid{0.0f};
  int rlh_full = 0, rlw_full = 0;
  if (use_ref) {
    rlh_full = ref_latent_5d->shape(3);
    rlw_full = ref_latent_5d->shape(4);
    ref_grid = mx::transpose(mx::astype(*ref_latent_5d, mx::bfloat16), {0, 2, 3, 4, 1});
    mx::eval(ref_grid);
  }

  struct PreparedTile {
    MultiDiffTile box;
    mx::array mask_2d{0.0f};
    mx::array cos_r{0.0f};
    mx::array sin_r{0.0f};
    mx::array tile_bin_mask{0.0f};
    bool has_ref = false;
    int rth = 0;
    int rtw = 0;
    float off_h = 0.0f;
    float off_w = 0.0f;
    mx::array ref_tokens{0.0f};
  };
  std::vector<PreparedTile> prepared;
  prepared.reserve(tiles.size());

  const float scale_h_full = use_ref ? (static_cast<float>(lh) / static_cast<float>(rlh_full)) : 1.0f;
  const float scale_w_full = use_ref ? (static_cast<float>(lw) / static_cast<float>(rlw_full)) : 1.0f;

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
    pt.tile_bin_mask = mx::reshape(
        mx::slice(mask_grid, {0, 0, tb.y0, tb.x0}, {1, lf, tb.y1, tb.x1}),
        {lf * th * tw});

    int ry0 = 0, ry1 = 0, rx0 = 0, rx1 = 0, rth = 0, rtw = 0;
    float off_h = 0.0f, off_w = 0.0f;
    if (use_ref) {
      ry0 = std::clamp((tb.y0 * rlh_full) / lh, 0, rlh_full - 1);
      ry1 = std::clamp(std::max(ry0 + 1, (tb.y1 * rlh_full + lh - 1) / lh), ry0 + 1, rlh_full);
      rx0 = std::clamp((tb.x0 * rlw_full) / lw, 0, rlw_full - 1);
      rx1 = std::clamp(std::max(rx0 + 1, (tb.x1 * rlw_full + lw - 1) / lw), rx0 + 1, rlw_full);
      rth = ry1 - ry0;
      rtw = rx1 - rx0;
      off_h = static_cast<float>(ry0) * scale_h_full - static_cast<float>(tb.y0);
      off_w = static_cast<float>(rx0) * scale_w_full - static_cast<float>(tb.x0);
      const int n_rt = lf * rth * rtw;
      pt.ref_tokens = mx::reshape(
          mx::slice(ref_grid, {0, 0, ry0, rx0, 0}, {1, lf, ry1, rx1, 128}),
          {n_rt, 128});
      pt.tile_bin_mask = mx::concatenate({pt.tile_bin_mask, mx::zeros({n_rt}, mx::float32)}, 0);
      pt.has_ref = true;
      pt.rth = rth;
      pt.rtw = rtw;
      pt.off_h = off_h;
      pt.off_w = off_w;
    }

    // Share identical RoPE tables across tiles (saves ~6 GB VRAM on 8K MultiDiffusion with ref2x!)
    bool reused = false;
    for (const auto& prev : prepared) {
      if ((prev.box.y1 - prev.box.y0) == th && (prev.box.x1 - prev.box.x0) == tw &&
          prev.has_ref == pt.has_ref &&
          (!pt.has_ref || (prev.rth == rth && prev.rtw == rtw &&
                           std::abs(prev.off_h - off_h) < 1e-4f &&
                           std::abs(prev.off_w - off_w) < 1e-4f))) {
        pt.cos_r = prev.cos_r;
        pt.sin_r = prev.sin_r;
        reused = true;
        break;
      }
    }
    if (!reused) {
      auto [cr, sr] = computeVideoRopeCosSin(lf, th, tw, cond_fps);
      if (pt.has_ref) {
        auto [cr_ref, sr_ref] = computeVideoRopeCosSin(
            lf, rth, rtw, cond_fps, scale_h_full, scale_w_full, off_h, off_w);
        pt.cos_r = mx::concatenate({cr, cr_ref}, 0);
        pt.sin_r = mx::concatenate({sr, sr_ref}, 0);
      } else {
        pt.cos_r = std::move(cr);
        pt.sin_r = std::move(sr);
      }
      mx::eval({pt.cos_r, pt.sin_r});
    }
    if (pt.has_ref) mx::eval(pt.ref_tokens);
    mx::eval({pt.mask_2d, pt.tile_bin_mask});
    prepared.push_back(std::move(pt));
  }

  for (int i = 0; i < num_steps; ++i) {
    if (is_cancelled && is_cancelled()) {
      throw std::runtime_error("cancelled");
    }
    const float sigma = sigmas[i];
    const float sigma_next = sigmas[i + 1];
    const StepScalars sc = computeStepScalarsFp64(sigma, sigma_next, eta_clamped);

    const bool do_apg = (g_scale > 1.01f && (sigma >= 0.55f || i == 0));
    TextKvCache text_kv = precomputeTextKvForStep(text_bf16, sigma);
    TextKvCache uncond_kv;
    if (do_apg) uncond_kv = precomputeTextKvForStep(uncond_bf16, sigma);
    mx::array vel_acc = mx::zeros({1, lf, lh, lw, 128}, mx::float32);
    mx::array wgt_acc = mx::zeros({1, 1, lh, lw, 1}, mx::float32);

    for (const auto& pt : prepared) {
      if (is_cancelled && is_cancelled()) {
        throw std::runtime_error("cancelled");
      }
      const auto& tb = pt.box;
      const int th = tb.y1 - tb.y0;
      const int tw = tb.x1 - tb.x0;
      const int n_tile = lf * th * tw;

      mx::array t_sub = mx::reshape(
          mx::slice(x_grid, {0, 0, tb.y0, tb.x0, 0}, {1, lf, tb.y1, tb.x1, 128}),
          {n_tile, 128});
      mx::array t_in = pt.has_ref ? mx::concatenate({t_sub, pt.ref_tokens}, 0) : t_sub;
      mx::array v_tile = forwardVelocity(
          t_in, pt.tile_bin_mask, sigma, th * tw, text_bf16, pt.cos_r, pt.sin_r, &text_kv);
      if (pt.has_ref) v_tile = mx::slice(v_tile, {0, 0}, {n_tile, 128});
      if (do_apg) {
        mx::array v_u_tile = forwardVelocity(
            t_in, pt.tile_bin_mask, sigma, th * tw, uncond_bf16, pt.cos_r, pt.sin_r, &uncond_kv);
        if (pt.has_ref) v_u_tile = mx::slice(v_u_tile, {0, 0}, {n_tile, 128});
        v_tile = fusedApgGuidedVelocityMetal(v_tile, v_u_tile, g_scale, 0.25f, 2.2f);
      }
      mx::array v_grid = mx::reshape(mx::astype(v_tile, mx::float32), {1, lf, th, tw, 128});

      mx::array cur_v = mx::slice(vel_acc, {0, 0, tb.y0, tb.x0, 0}, {1, lf, tb.y1, tb.x1, 128});
      vel_acc = mx::slice_update(
          vel_acc, mx::add(cur_v, mx::multiply(v_grid, pt.mask_2d)),
          {0, 0, tb.y0, tb.x0, 0}, {1, lf, tb.y1, tb.x1, 128});

      mx::array cur_w = mx::slice(wgt_acc, {0, 0, tb.y0, tb.x0, 0}, {1, 1, tb.y1, tb.x1, 1});
      wgt_acc = mx::slice_update(
          wgt_acc, mx::add(cur_w, pt.mask_2d),
          {0, 0, tb.y0, tb.x0, 0}, {1, 1, tb.y1, tb.x1, 1});
      mx::eval({vel_acc, wgt_acc});
    }

    mx::array vel_global = mx::reshape(
        mx::astype(mx::divide(vel_acc, mx::maximum(wgt_acc, mx::array(1e-6f, mx::float32))), mx::bfloat16),
        {n_tokens, 128});

    // Draw full-canvas ancestral step_noise ONCE globally after MultiDiffusion fusion!
    mx::array step_noise = dummy_noise;
    if (sc.c_noise > 0.0f) {
      auto keys = mx::random::split(ancestral_key, 2);
      ancestral_key = mx::squeeze(mx::slice(keys, {0, 0}, {1, 2}), 0);
      mx::array step_key = mx::squeeze(mx::slice(keys, {1, 0}, {2, 2}), 0);
      step_noise = mx::random::normal({n_tokens, 128}, mx::float32, 0.0f, 1.0f, step_key);
    }

    x_tokens = fusedEulerAncestralMaskedStepMetal(
        mx::reshape(x_grid, {n_tokens, 128}), vel_global, clean_tokens, mask_flat, step_noise,
        sigma, sc.c_x, sc.c_x0, sc.c_noise);
    x_grid = mx::reshape(x_tokens, {1, lf, lh, lw, 128});
    mx::eval(x_grid);
    mx::clear_cache();
    if (on_step) on_step(i + 1, num_steps);
  }

  mx::array out_latent = mx::transpose(x_grid, {0, 4, 1, 2, 3});
  mx::eval(out_latent);
  return {out_latent, true};
}

mx::array FxVideoDit::editFromSource(const SourceEditInputs& in) const {
  if (!in.source_latent || !in.start_latent || !in.binary_mask_5d || !in.text || !in.source_text ||
      in.source_latent->ndim() != 5 || in.source_latent->shape(1) != 128 ||
      in.source_latent->shape() != in.start_latent->shape()) {
    throw std::invalid_argument("FxVideoDit::editFromSource invalid latents or prompts");
  }
  const auto& shp = in.source_latent->shape();
  const int lf = shp[2], lh = shp[3], lw = shp[4];
  const int n_tokens = lf * lh * lw;
  if (static_cast<int64_t>(in.binary_mask_5d->size()) != n_tokens || in.binary_mask_5d->shape(2) != lf) {
    throw std::invalid_argument("FxVideoDit::editFromSource mask shape mismatch");
  }
  if (in.sigmas.size() < 2 || !(in.sigmas.front() <= 1.0f) || in.sigmas.back() < 0.0f) {
    throw std::invalid_argument("FxVideoDit::editFromSource invalid sigma schedule");
  }
  for (size_t i = 0; i + 1 < in.sigmas.size(); ++i) {
    if (!(in.sigmas[i] > in.sigmas[i + 1])) throw std::invalid_argument("sigmas schedule must be strictly decreasing");
  }
  const float cond_fps = std::min((in.fps > 0.0f && std::isfinite(in.fps)) ? in.fps : 24.0f, 30.0f);
  const float g_scale = std::isfinite(in.guidance_scale) ? std::clamp(in.guidance_scale, 1.0f, 8.0f) : 1.0f;
  auto textOf = [](const mx::array& t) { return mx::astype((t.ndim() == 3) ? mx::squeeze(t, 0) : t, mx::bfloat16); };
  const mx::array text = textOf(*in.text);
  const mx::array source_text = textOf(*in.source_text);
  auto gridOf = [&](const mx::array& z) { return mx::transpose(mx::astype(z, mx::float32), {0, 2, 3, 4, 1}); };
  const mx::array source = gridOf(*in.source_latent);
  mx::array edit = gridOf(*in.start_latent);
  const mx::array mask = mx::astype(
      mx::greater_equal(mx::reshape(*in.binary_mask_5d, {1, lf, lh, lw, 1}), mx::array(0.5f)), mx::float32);

  // Explicit carried-edit mask: ONLY editable cells in groups [0, shared_groups) carried from previous chunk.
  // Unmasked background cells in [0, shared_groups) stay carried == 0 so they remain in reference_index!
  const int shared_groups = std::clamp(in.shared_groups, 0, lf);
  mx::array carried = mx::zeros({1, lf, lh, lw, 1}, mx::float32);
  if (shared_groups > 0) {
    if (in.release_mask && in.release_mask->ndim() == 5 && in.release_mask->shape(2) == lf) {
      mx::array rel_sub = mx::astype(
          mx::greater_equal(
              mx::reshape(mx::slice(*in.release_mask, {0, 0, 0, 0, 0}, {1, 1, shared_groups, lh, lw}),
                          {1, shared_groups, lh, lw, 1}),
              mx::array(0.5f)),
          mx::float32);
      carried = mx::slice_update(carried, rel_sub, {0, 0, 0, 0, 0}, {1, shared_groups, lh, lw, 1});
    } else {
      mx::array diff_sub = mx::astype(
          mx::any(mx::not_equal(mx::slice(source, {0, 0, 0, 0, 0}, {1, shared_groups, lh, lw, 128}),
                                mx::slice(edit, {0, 0, 0, 0, 0}, {1, shared_groups, lh, lw, 128})),
                  -1, /*keepdims=*/true),
          mx::float32);
      carried = mx::slice_update(carried, diff_sub, {0, 0, 0, 0, 0}, {1, shared_groups, lh, lw, 1});
    }
  }
  const mx::array wide_mask = mx::subtract(mx::array(1.0f), carried);
  mx::eval({carried, wide_mask});

  const int num_steps = static_cast<int>(in.sigmas.size()) - 1;
  // Disable release on Preview (<= 3 steps) so overlap edits are never erased with only 1 step left.
  const int release = (num_steps > 3 && in.release_mask && in.earlier_at > in.release) ? std::max(0, in.release) : 0;
  std::vector<mx::array> masks{mask};
  for (int r = 1; r <= release; ++r) {
    const int j = in.earlier_at - r;
    const mx::array again = mx::astype(
        mx::greater_equal(mx::reshape(mx::slice(*in.release_mask, {0, 0, j, 0, 0}, {1, 1, j + 1, lh, lw}), {1, 1, lh, lw, 1}), mx::array(0.5f)), mx::float32);
    masks.push_back(mx::slice_update(masks.back(), again, {0, j, 0, 0, 0}, {1, j + 1, lh, lw, 1}));
  }

  // Strictly disjoint KV-Edit partition per mask state:
  //   index     = editable OR carried tokens (evaluated in target streams)
  //   reference = complement (clean unmasked background tokens, provided by source stream K/V)
  // index ∩ reference = ∅ and index ∪ reference = {0..n-1} -> exact 1x attention weight everywhere & exact null-edit invariance!
  struct Cells {
    int count = 0;
    mx::array index{0};      // tokens evaluated in the edit passes
    mx::array reference{0};  // strictly disjoint source-stream K/V tokens
    mx::array inverse{0};    // token -> row of index, `count` where not evaluated
    mx::array mask{0.0f};    // 1 = noised
  };
  struct Tile {
    MultiDiffTile box;
    Cells wide;
    std::vector<Cells> narrow;  // one per entry of masks
    mx::array weight{0.0f};
    mx::array cos_r{0.0f};
    mx::array sin_r{0.0f};
  };
  const auto boxes = planMultiDiffusionTiles(lh, lw);
  std::vector<Tile> tiles;
  tiles.reserve(boxes.size());
  for (const auto& b : boxes) {
    const int th = b.y1 - b.y0, tw = b.x1 - b.x0;
    int top = 0, bot = 0, left = 0, right = 0;
    for (const auto& n : boxes) {
      if (n.x0 == b.x0 && n.x1 == b.x1) {
        if (n.y0 < b.y0 && n.y1 > b.y0) top = std::max(top, n.y1 - b.y0);
        if (n.y0 < b.y1 && n.y1 > b.y1) bot = std::max(bot, b.y1 - n.y0);
      }
      if (n.y0 == b.y0 && n.y1 == b.y1) {
        if (n.x0 < b.x0 && n.x1 > b.x0) left = std::max(left, n.x1 - b.x0);
        if (n.x0 < b.x1 && n.x1 > b.x1) right = std::max(right, b.x1 - n.x0);
      }
    }
    const auto wy = buildZeroCliffTileWeights1D(th, b.touch_top, b.touch_bottom, top, bot);
    const auto wx = buildZeroCliffTileWeights1D(tw, b.touch_left, b.touch_right, left, right);
    Tile t;
    t.box = b;
    t.weight = mx::multiply(mx::array(wy.data(), {1, 1, th, 1, 1}, mx::float32),
                            mx::array(wx.data(), {1, 1, 1, tw, 1}, mx::float32));
    const int n = lf * th * tw;
    auto cropMask = [&](const mx::array& m) {
      mx::array c = mx::contiguous(mx::reshape(mx::slice(m, {0, 0, b.y0, b.x0, 0}, {1, lf, b.y1, b.x1, 1}), {n}));
      mx::eval(c);
      return c;
    };
    const mx::array tile_carried = cropMask(carried);
    auto cellsOf = [&](const mx::array& m) {
      Cells c;
      c.mask = cropMask(m);
      mx::array on = mx::maximum(c.mask, tile_carried);
      mx::eval(on);
      const float* on_p = on.data<float>();
      std::vector<int32_t> idx, ref_idx;
      idx.reserve(static_cast<size_t>(n));
      ref_idx.reserve(static_cast<size_t>(n));
      for (int i = 0; i < n; ++i) {
        if (on_p[i] >= 0.5f) idx.push_back(i);
        else ref_idx.push_back(i);
      }
      c.count = static_cast<int>(idx.size());
      std::vector<int32_t> inv(static_cast<size_t>(n), c.count);
      for (int i = 0; i < c.count; ++i) inv[static_cast<size_t>(idx[static_cast<size_t>(i)])] = i;
      if (c.count > 0) c.index = mx::array(idx.data(), {c.count}, mx::int32);
      c.reference = ref_idx.empty() ? mx::zeros({0}, mx::int32)
                                    : mx::array(ref_idx.data(), {static_cast<int>(ref_idx.size())}, mx::int32);
      c.inverse = mx::array(inv.data(), {n}, mx::int32);
      return c;
    };
    if (in.wide_first_step) t.wide = cellsOf(wide_mask);
    for (const mx::array& m : masks) t.narrow.push_back(cellsOf(m));
    const Tile* same = nullptr;
    for (const auto& p : tiles) {
      if (p.box.y1 - p.box.y0 == th && p.box.x1 - p.box.x0 == tw) same = &p;
    }
    if (same) {
      t.cos_r = same->cos_r;
      t.sin_r = same->sin_r;
    } else {
      auto [c, s] = computeVideoRopeCosSin(lf, th, tw, cond_fps);
      t.cos_r = c;
      t.sin_r = s;
    }
    mx::eval({t.weight, t.cos_r, t.sin_r});
    tiles.push_back(std::move(t));
  }
  mx::eval({source, edit, mask, text, source_text});

  // Pure inversion-free FlowEdit all the way to sigma_next = 0.0:
  // Along the linear trajectory Z_s^FE = X_src + (s0 - s)*(X_tgt - X_src), z_edit = edit + s*(eps - source) is strictly
  // on-manifold at every step, and integrating ds * (v_tgt - v_src) to s_next = 0 lands cleanly on target data with exact
  // unedited-region cancellation and source-background KV anchoring through the very last step.
  int first_step = 0;
  mx::array anew = mx::array(1.0f);
  bool any_anew = !in.earlier_edit;
  if (in.earlier_edit) {
    while (first_step + 2 < num_steps && in.sigmas[static_cast<size_t>(first_step)] > 0.70f * in.sigmas.front()) ++first_step;
    const int a = in.earlier_at, b = a + in.earlier_edit->shape(2);
    any_anew = b < lf;
    std::vector<float> later(static_cast<size_t>(lf));
    for (int j = b; j < lf; ++j) later[static_cast<size_t>(j)] = 1.0f;
    anew = mx::array(later.data(), {1, lf, 1, 1, 1}, mx::float32);
    const mx::array d = mx::astype(mx::transpose(*in.earlier_edit, {0, 2, 3, 4, 1}), mx::float32);
    const mx::array m = mx::slice(mask, {0, a, 0, 0, 0}, {1, b, lh, lw, 1});
    // Exact linear-trajectory share (1 - s_first / s0) without hold[0] overshoot!
    const float part = std::clamp(1.0f - in.sigmas[static_cast<size_t>(first_step)] / in.sigmas.front(), 0.15f, 0.55f);
    const mx::array begun = mx::add(mx::slice(edit, {0, a, 0, 0, 0}, {1, b, lh, lw, 128}),
                                    mx::multiply(m, mx::multiply(mx::array(part, mx::float32), d)));
    edit = mx::slice_update(edit, begun, {0, a, 0, 0, 0}, {1, b, lh, lw, 128});
    mx::eval(edit);
  }
  int released = 0;
  const bool start_equals_source = (shared_groups == 0 && !in.earlier_edit);
  const int start_step = any_anew ? 0 : first_step;
  for (int i = start_step; i < num_steps; ++i) {
    if (in.is_cancelled && in.is_cancelled()) throw std::runtime_error("cancelled");
    const float s = in.sigmas[i];
    const float ds = in.sigmas[i + 1] - s;

    // Cross-chunk aligned per-group Gaussian noise keyed by absolute latent group index (start_group + f)!
    std::vector<mx::array> eps_groups;
    eps_groups.reserve(static_cast<size_t>(lf));
    for (int f = 0; f < lf; ++f) {
      const uint64_t gkey = in.seed + 77ULL * static_cast<uint64_t>(i) +
                            10007ULL * static_cast<uint64_t>(std::max(0, in.start_group) + f);
      eps_groups.push_back(mx::random::normal({1, 1, lh, lw, 128}, mx::float32, 0.0f, 1.0f, mx::random::key(gkey)));
    }
    mx::array eps = (lf == 1) ? eps_groups[0] : mx::concatenate(eps_groups, 1);
    const bool wide = in.wide_first_step && i == 0;

    // Dynamic release trigger: ensures every released overlap group gets >= 2 steps on Balanced / Fast without ever missing.
    while (released < release && i < num_steps - 1 &&
           (s <= (released == 0 ? 0.68f : 0.45f) * in.sigmas.front() ||
            (num_steps - 1 - i) <= (release - released))) {
      const int j = in.earlier_at - 1 - released;
      const mx::array was = mx::slice(edit, {0, j, 0, 0, 0}, {1, j + 1, lh, lw, 128});
      const mx::array plate = mx::slice(source, {0, j, 0, 0, 0}, {1, j + 1, lh, lw, 128});
      const mx::array m = mx::slice(masks[static_cast<size_t>(released) + 1], {0, j, 0, 0, 0}, {1, j + 1, lh, lw, 1});
      const mx::array less = mx::multiply(mx::multiply(m, mx::array(s / in.sigmas.front())), mx::subtract(was, plate));
      edit = mx::slice_update(edit, mx::subtract(was, less), {0, j, 0, 0, 0}, {1, j + 1, lh, lw, 128});
      ++released;
    }

    const mx::array& now = masks[static_cast<size_t>(released)];
    mx::array shift = mx::multiply(wide ? wide_mask : now, mx::multiply(mx::array(s), mx::subtract(eps, source)));
    mx::array z_src = mx::astype(mx::add(source, shift), mx::bfloat16);
    mx::array z_edit = mx::astype(mx::add(edit, shift), mx::bfloat16);
    mx::eval({z_src, z_edit});

    // Relative low-sigma APG gating + zero-cost step-0 v[2] reuse when z_edit == z_src!
    // Relative threshold (0.48 * s0) + `i == start_step` keeps Chunk 0 and Chunk 1+ APG parity across ALL edit strengths.
    const bool do_apg = (g_scale > 1.01f) && (s >= 0.48f * in.sigmas.front() || i == start_step);
    const bool reuse_v0_as_v2 = (i == 0 && start_equals_source);
    const bool need_v2_stream = do_apg && !reuse_v0_as_v2;

    TextKvCache kv = precomputeTextKvForStep(text, s);
    TextKvCache src_kv = precomputeTextKvForStep(source_text, s);
    mx::array acc = mx::zeros({1, lf, lh, lw, 128}, mx::float32);
    mx::array wgt = mx::zeros({1, 1, lh, lw, 1}, mx::float32);
    for (const Tile& t : tiles) {
      const auto& b = t.box;
      const int th = b.y1 - b.y0, tw = b.x1 - b.x0, n = lf * th * tw;
      auto crop = [&](const mx::array& g) {
        return mx::reshape(mx::slice(g, {0, 0, b.y0, b.x0, 0}, {1, lf, b.y1, b.x1, 128}), {n, 128});
      };
      mx::array dv = mx::zeros({n, 128}, mx::float32);
      const Cells& c = wide ? t.wide : t.narrow[static_cast<size_t>(released)];
      if (c.count > 0) {
        std::vector<StreamText> texts{{&text, &kv}};
        if (need_v2_stream) texts.push_back({&source_text, &src_kv});
        auto v = forwardVelocityWithSource(
            crop(z_src), crop(z_edit), c.index, c.reference, c.mask, s, th * tw,
            {&source_text, &src_kv}, texts, t.cos_r, t.sin_r, in.is_cancelled);
        const bool full_c = (c.count == n);
        mx::array v0_sub = full_c ? v[0] : mx::take(v[0], c.index, 0);
        mx::array vt = v[1];
        if (do_apg) {
          const mx::array& v_base = reuse_v0_as_v2 ? v0_sub : v[2];
          vt = fusedApgGuidedVelocityMetal(v[1], v_base, g_scale, 0.25f, 2.2f);
        }
        mx::array d = mx::subtract(mx::astype(vt, mx::float32), mx::astype(v0_sub, mx::float32));
        dv = full_c ? d : mx::take(mx::concatenate({d, mx::zeros({1, 128}, mx::float32)}, 0), c.inverse, 0);
      }
      dv = mx::multiply(mx::reshape(dv, {1, lf, th, tw, 128}), t.weight);
      acc = mx::slice_update(acc, mx::add(mx::slice(acc, {0, 0, b.y0, b.x0, 0}, {1, lf, b.y1, b.x1, 128}), dv),
                             {0, 0, b.y0, b.x0, 0}, {1, lf, b.y1, b.x1, 128});
      wgt = mx::slice_update(wgt, mx::add(mx::slice(wgt, {0, 0, b.y0, b.x0, 0}, {1, 1, b.y1, b.x1, 1}), t.weight),
                             {0, 0, b.y0, b.x0, 0}, {1, 1, b.y1, b.x1, 1});
      mx::eval({acc, wgt});
    }
    mx::array vel = mx::divide(acc, mx::maximum(wgt, mx::array(1e-6f)));
    edit = mx::add(edit, mx::multiply(i < first_step ? mx::multiply(now, anew) : now, mx::multiply(mx::array(ds), vel)));
    mx::eval(edit);
    mx::clear_cache();
    if (in.on_step) in.on_step(i + 1, num_steps);
  }
  mx::array out = mx::contiguous(mx::astype(mx::transpose(edit, {0, 4, 1, 2, 3}), mx::bfloat16));
  mx::eval(out);
  return out;
}

}  // namespace ltxfx
