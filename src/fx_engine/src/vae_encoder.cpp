#include "ltxfx/vae_encoder.h"

#include <algorithm>
#include <stdexcept>
#include <unordered_map>

#include "ltxfx/metal_kernels.h"

namespace ltxfx {

namespace {

std::string stripPref(const std::string& k, const std::string& p) {
  return k.rfind(p, 0) == 0 ? k.substr(p.size()) : k;
}

const mx::array& req(const std::unordered_map<std::string, mx::array>& sd, const std::string& k) {
  auto it = sd.find(k);
  if (it == sd.end()) throw std::runtime_error("Missing VFX VAE encoder weight: " + k);
  return it->second;
}

mx::array patchifySpatial4(const mx::array& x) {
  int B = x.shape(0), F = x.shape(1), H = x.shape(2), W = x.shape(3), C = x.shape(4);
  mx::array y = mx::reshape(x, {B, F, H / 4, 4, W / 4, 4, C});
  y = mx::transpose(y, {0, 1, 2, 4, 6, 5, 3});  // W before H
  return mx::reshape(y, {B, F, H / 4, W / 4, C * 16});
}

mx::array spaceToDepth(const mx::array& x, const std::array<int, 3>& stride) {
  int B = x.shape(0), Df = x.shape(1), Hf = x.shape(2), Wf = x.shape(3), C = x.shape(4);
  int st = stride[0], sh = stride[1], sw = stride[2];
  int D = Df / st, H = Hf / sh, W = Wf / sw;
  mx::array y = mx::reshape(x, {B, D, st, H, sh, W, sw, C});
  y = mx::transpose(y, {0, 1, 3, 5, 7, 2, 4, 6});
  return mx::reshape(y, {B, D, H, W, C * st * sh * sw});
}

}  // namespace

void FxVaeEncoder::clear() {
  loaded_ = false;
  conv_in_ = Conv3dW{};
  stage0_.clear();
  down1_ = DownsampleW{};
  stage2_.clear();
  down3_ = DownsampleW{};
  stage4_.clear();
  down5_ = DownsampleW{};
  stage6_.clear();
  down7_ = DownsampleW{};
  stage8_.clear();
  conv_out_ = Conv3dW{};
  mean_of_means_ = mx::array(0.0f);
  std_of_means_ = mx::array(1.0f);
}

void FxVaeEncoder::load(const std::string& weights_path) {
  clear();
  auto [raw, meta] = mx::load_safetensors(weights_path);
  std::unordered_map<std::string, mx::array> sd_fp32;
  sd_fp32.reserve(raw.size());
  for (auto& [k, v] : raw) {
    sd_fp32.emplace(stripPref(k, "vae_encoder."), mx::astype(v, mx::float32));
  }
  raw.clear();

  // Pre-cache BOTH FP32 and BF16 views (~0.95 GB total) so AutoMixed (2x faster BF16) and
  // ExactFp32 switch instantaneously with zero weight-reload or per-call casting!
  auto loadConv = [&](const std::string& p) -> Conv3dW {
    Conv3dW c;
    c.weight_fp32 = req(sd_fp32, p + ".conv.weight");
    c.bias_fp32 = req(sd_fp32, p + ".conv.bias");
    c.weight_bf16 = mx::astype(c.weight_fp32, mx::bfloat16);
    c.bias_bf16 = mx::astype(c.bias_fp32, mx::bfloat16);
    return c;
  };
  auto loadStage = [&](int idx, int nblocks) -> std::vector<ResBlockW> {
    std::vector<ResBlockW> st(nblocks);
    for (int i = 0; i < nblocks; ++i) {
      std::string p = "down_blocks." + std::to_string(idx) + ".res_blocks." + std::to_string(i);
      st[i].conv1 = loadConv(p + ".conv1");
      st[i].conv2 = loadConv(p + ".conv2");
    }
    return st;
  };
  auto loadDown = [&](int idx, int in_c, int out_c, std::array<int, 3> stride) -> DownsampleW {
    DownsampleW d;
    d.stride = stride;
    d.group_size = (in_c * stride[0] * stride[1] * stride[2]) / out_c;
    d.conv = loadConv("down_blocks." + std::to_string(idx) + ".conv");
    return d;
  };

  conv_in_ = loadConv("conv_in");
  stage0_ = loadStage(0, 4);
  down1_ = loadDown(1, 128, 256, {1, 2, 2});
  stage2_ = loadStage(2, 6);
  down3_ = loadDown(3, 256, 512, {2, 1, 1});
  stage4_ = loadStage(4, 4);
  down5_ = loadDown(5, 512, 1024, {2, 2, 2});
  stage6_ = loadStage(6, 2);
  down7_ = loadDown(7, 1024, 1024, {2, 2, 2});
  stage8_ = loadStage(8, 2);
  conv_out_ = loadConv("conv_out");

  std::string mean_k = sd_fp32.count("per_channel_statistics._mean_of_means")
                           ? "per_channel_statistics._mean_of_means"
                           : "per_channel_statistics.mean_of_means";
  std::string std_k = sd_fp32.count("per_channel_statistics._std_of_means")
                          ? "per_channel_statistics._std_of_means"
                          : "per_channel_statistics.std_of_means";
  mean_of_means_ = mx::reshape(req(sd_fp32, mean_k), {1, 1, 1, 1, 128});
  std_of_means_ = mx::reshape(req(sd_fp32, std_k), {1, 1, 1, 1, 128});

  std::vector<mx::array> all;
  auto pushC = [&](const Conv3dW& c) {
    all.push_back(c.weight_fp32);
    all.push_back(c.bias_fp32);
    all.push_back(c.weight_bf16);
    all.push_back(c.bias_bf16);
  };
  auto pushS = [&](const std::vector<ResBlockW>& st) {
    for (const auto& r : st) {
      pushC(r.conv1);
      pushC(r.conv2);
    }
  };
  pushC(conv_in_);
  pushS(stage0_);
  pushC(down1_.conv);
  pushS(stage2_);
  pushC(down3_.conv);
  pushS(stage4_);
  pushC(down5_.conv);
  pushS(stage6_);
  pushC(down7_.conv);
  pushS(stage8_);
  pushC(conv_out_);
  all.push_back(mean_of_means_);
  all.push_back(std_of_means_);
  mx::eval(all);
  loaded_ = true;
}

mx::array FxVaeEncoder::runCausalConv3d(const mx::array& x, const Conv3dW& c, bool use_bf16) {
  int B = x.shape(0), H = x.shape(2), W = x.shape(3), C = x.shape(4);
  mx::array f0 = mx::slice(x, {0, 0, 0, 0, 0}, {B, 1, H, W, C});
  mx::array xp = mx::concatenate({f0, f0, x}, 1);
  const mx::array& w = use_bf16 ? c.weight_bf16 : c.weight_fp32;
  const mx::array& b = use_bf16 ? c.bias_bf16 : c.bias_fp32;
  mx::array y = mx::conv3d(xp, w, {1, 1, 1}, {0, 1, 1}, {1, 1, 1}, 1);
  return mx::add(y, b);
}

mx::array FxVaeEncoder::runResBlock(const mx::array& x, const ResBlockW& rb, bool use_bf16) {
  mx::array h = runCausalConv3d(fusedPixelNormSilu(x), rb.conv1, use_bf16);
  h = runCausalConv3d(fusedPixelNormSilu(h), rb.conv2, use_bf16);
  return mx::add(h, x);
}

mx::array FxVaeEncoder::runDownsample(const mx::array& x, const DownsampleW& ds, bool use_bf16) {
  mx::array cur = x;
  if (ds.stride[0] == 2) {
    int B = cur.shape(0), H = cur.shape(2), W = cur.shape(3), C = cur.shape(4);
    mx::array f0 = mx::slice(cur, {0, 0, 0, 0, 0}, {B, 1, H, W, C});
    cur = mx::concatenate({f0, cur}, 1);
  }
  mx::array x_in = spaceToDepth(cur, ds.stride);
  if (ds.group_size > 1) {
    int B = x_in.shape(0), D = x_in.shape(1), H = x_in.shape(2), W = x_in.shape(3), Ct = x_in.shape(4);
    int Co = Ct / ds.group_size;
    x_in = mx::mean(mx::reshape(x_in, {B, D, H, W, Co, ds.group_size}), -1);
  }
  mx::array x_conv = spaceToDepth(runCausalConv3d(cur, ds.conv, use_bf16), ds.stride);
  return mx::add(x_conv, x_in);
}

mx::array FxVaeEncoder::encodeSingle(const mx::array& pixels_bfhwc, bool use_bf16) const {
  const mx::Dtype target_dt = use_bf16 ? mx::bfloat16 : mx::float32;
  mx::array x = (pixels_bfhwc.dtype() == target_dt) ? pixels_bfhwc : mx::astype(pixels_bfhwc, target_dt);
  x = patchifySpatial4(x);
  x = runCausalConv3d(x, conv_in_, use_bf16);
  mx::eval(x);
  for (const auto& rb : stage0_) {
    x = runResBlock(x, rb, use_bf16);
    mx::eval(x);
  }
  x = runDownsample(x, down1_, use_bf16);
  mx::eval(x);
  for (const auto& rb : stage2_) {
    x = runResBlock(x, rb, use_bf16);
    mx::eval(x);
  }
  x = runDownsample(x, down3_, use_bf16);
  mx::eval(x);
  for (const auto& rb : stage4_) {
    x = runResBlock(x, rb, use_bf16);
    mx::eval(x);
  }
  x = runDownsample(x, down5_, use_bf16);
  for (const auto& rb : stage6_) x = runResBlock(x, rb, use_bf16);
  mx::eval(x);
  x = runDownsample(x, down7_, use_bf16);
  for (const auto& rb : stage8_) x = runResBlock(x, rb, use_bf16);

  x = runCausalConv3d(fusedPixelNormSilu(x), conv_out_, use_bf16);
  int B = x.shape(0), F = x.shape(1), H = x.shape(2), W = x.shape(3);
  x = mx::slice(x, {0, 0, 0, 0, 0}, {B, F, H, W, 128});
  // Normalize strictly in FP32, then return bfloat16 matching LTX-2.5 DiT input dtype.
  x = mx::astype(
      mx::divide(mx::subtract(mx::astype(x, mx::float32), mean_of_means_), std_of_means_),
      mx::bfloat16);
  return mx::transpose(x, {0, 4, 1, 2, 3});
}

std::pair<mx::array, bool> FxVaeEncoder::encode(
    const mx::array& pixels_bfhwc,
    VaePrecision precision,
    int64_t max_untiled_volume) const {
  if (!loaded_) throw std::runtime_error("FxVaeEncoder not loaded");
  if (pixels_bfhwc.ndim() != 5 || pixels_bfhwc.shape(4) != 3) {
    throw std::invalid_argument("FxVaeEncoder expects (B, F, H, W, 3) pixels");
  }
  const int B = pixels_bfhwc.shape(0);
  const int F = pixels_bfhwc.shape(1);
  const int H = pixels_bfhwc.shape(2);
  const int W = pixels_bfhwc.shape(3);
  if (B <= 0 || F <= 0 || H <= 0 || W <= 0 || (H % 32) != 0 || (W % 32) != 0 || ((F - 1) % 8) != 0) {
    throw std::invalid_argument("FxVaeEncoder requires H%32==0, W%32==0, and (F-1)%8==0");
  }

  const bool use_bf16 = (precision == VaePrecision::AutoMixed);
  const int64_t area = static_cast<int64_t>(H) * W;
  const int64_t vol = static_cast<int64_t>(F) * area;
  // BF16 conv3d im2col uses 50% less memory than FP32:
  //   - BF16 untiled cap: vol <= 80M (covers 4K x 9f = 75.2M untiled at ~55 GB peak, and 1080p x 33f!)
  //   - FP32 untiled cap: vol <= 36M (4K x 9f tiles cleanly at ~46 GB peak!)
  const int64_t default_cap = use_bf16 ? 80000000LL : 36000000LL;
  const int64_t vol_cap = (max_untiled_volume > 0) ? std::min<int64_t>(default_cap, max_untiled_volume) : default_cap;
  if ((area <= 9000000LL && vol <= vol_cap) || (H <= 1024 && W <= 1024 && F <= 33)) {
    mx::array out = encodeSingle(pixels_bfhwc, use_bf16);
    mx::eval(out);
    return {out, false};
  }

  const int tile_px = (F > 41) ? 768 : 1024;
  const int overlap_px = 256;
  const int stride_px = tile_px - overlap_px;
  const int lf = 1 + (F - 1) / 8;
  const int lh = H / 32;
  const int lw = W / 32;

  mx::array acc = mx::zeros({B, 128, lf, lh, lw}, mx::float32);
  mx::array wgt = mx::zeros({B, 1, lf, lh, lw}, mx::float32);

  auto makeAxisStops = [](int len, int tile, int stride) {
    std::vector<int> s;
    for (int p = 0; p < len; p += stride) {
      int st = std::min(p, std::max(0, len - tile));
      if (s.empty() || s.back() != st) s.push_back(st);
      if (st + tile >= len) break;
    }
    return s;
  };
  auto ys = makeAxisStops(H, tile_px, stride_px);
  auto xs = makeAxisStops(W, tile_px, stride_px);

  auto buildTileWeights1D = [](int tl, int ov_left, int ov_right) {
    std::vector<float> w(tl, 1.0f);
    if (ov_left > 0) {
      w[0] = 0.0f;
      int span = std::min(ov_left, tl);
      for (int k = 1; k < span; ++k) {
        w[k] = static_cast<float>(k) / static_cast<float>(span);
      }
    }
    if (ov_right > 0) {
      w[tl - 1] = 0.0f;
      int span = std::min(ov_right, tl);
      for (int k = 1; k < span; ++k) {
        w[tl - 1 - k] = std::min(w[tl - 1 - k], static_cast<float>(k) / static_cast<float>(span));
      }
    }
    return w;
  };

  for (size_t yi = 0; yi < ys.size(); ++yi) {
    int y0 = ys[yi];
    int y1 = std::min(H, y0 + tile_px);
    int ly0 = y0 / 32, ly1 = y1 / 32, tlh = ly1 - ly0;
    int ov_top = (yi > 0) ? (std::min(H, ys[yi - 1] + tile_px) - y0) / 32 : 0;
    int ov_bot = (yi + 1 < ys.size()) ? (y1 - ys[yi + 1]) / 32 : 0;
    std::vector<float> wy = buildTileWeights1D(tlh, ov_top, ov_bot);

    for (size_t xi = 0; xi < xs.size(); ++xi) {
      int x0 = xs[xi];
      int x1 = std::min(W, x0 + tile_px);
      int lx0 = x0 / 32, lx1 = x1 / 32, tlw = lx1 - lx0;
      int ov_left = (xi > 0) ? (std::min(W, xs[xi - 1] + tile_px) - x0) / 32 : 0;
      int ov_right = (xi + 1 < xs.size()) ? (x1 - xs[xi + 1]) / 32 : 0;
      std::vector<float> wx = buildTileWeights1D(tlw, ov_left, ov_right);

      std::vector<float> m2d(static_cast<size_t>(tlh) * tlw);
      for (int r = 0; r < tlh; ++r) {
        for (int c = 0; c < tlw; ++c) m2d[static_cast<size_t>(r) * tlw + c] = wy[r] * wx[c];
      }
      mx::array mask(m2d.data(), {1, 1, 1, tlh, tlw}, mx::float32);

      mx::array sub = mx::slice(pixels_bfhwc, {0, 0, y0, x0, 0}, {B, F, y1, x1, 3});
      mx::array lat_tile = mx::astype(encodeSingle(sub, use_bf16), mx::float32);

      std::vector<std::pair<int, int>> pad_spec = {
          {0, 0}, {0, 0}, {0, 0}, {ly0, lh - ly1}, {lx0, lw - lx1}};
      acc = mx::add(acc, mx::pad(mx::multiply(lat_tile, mask), pad_spec));
      wgt = mx::add(wgt, mx::pad(mx::broadcast_to(mask, {B, 1, lf, tlh, tlw}), pad_spec));
      mx::eval(acc, wgt);
      mx::clear_cache();
    }
  }
  mx::array out = mx::astype(mx::divide(acc, mx::maximum(wgt, mx::array(1e-8f))), mx::bfloat16);
  mx::eval(out);
  return {out, true};
}

}  // namespace ltxfx
