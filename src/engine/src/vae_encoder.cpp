#include "ltxag/vae_encoder.h"

#include <algorithm>
#include <stdexcept>
#include <unordered_map>

#include "ltxag/metal_kernels.h"

namespace ltxag {

namespace {

std::string stripPref(const std::string& k, const std::string& p) {
  return k.rfind(p, 0) == 0 ? k.substr(p.size()) : k;
}

const mx::array& req(const std::unordered_map<std::string, mx::array>& sd, const std::string& k) {
  auto it = sd.find(k);
  if (it == sd.end()) throw std::runtime_error("Missing VAE encoder weight: " + k);
  return it->second;
}

// Exact match to ltx_core_mlx sampling.py:patchify_spatial (W before H!)
// (B, F, H, W, 3) -> (B, F, H/4, W/4, 48) with channel order (c, r_W, q_H)
mx::array patchifySpatial4(const mx::array& x) {
  int B = x.shape(0), F = x.shape(1), H = x.shape(2), W = x.shape(3), C = x.shape(4);
  mx::array y = mx::reshape(x, {B, F, H / 4, 4, W / 4, 4, C});
  y = mx::transpose(y, {0, 1, 2, 4, 6, 5, 3});  // B, F, H/4, W/4, C, r_W, q_H
  return mx::reshape(y, {B, F, H / 4, W / 4, C * 16});
}

// Exact match to ltx_core_mlx sampling.py:space_to_depth
// (B, D_full, H_full, W_full, C) -> (B, D, H, W, C * st * sh * sw)
// Channel order: (c, p1=temporal, p2=H, p3=W)
mx::array spaceToDepth(const mx::array& x, const std::array<int, 3>& stride) {
  int B = x.shape(0), Df = x.shape(1), Hf = x.shape(2), Wf = x.shape(3), C = x.shape(4);
  int st = stride[0], sh = stride[1], sw = stride[2];
  int D = Df / st, H = Hf / sh, W = Wf / sw;
  mx::array y = mx::reshape(x, {B, D, st, H, sh, W, sw, C});
  y = mx::transpose(y, {0, 1, 3, 5, 7, 2, 4, 6});
  return mx::reshape(y, {B, D, H, W, C * st * sh * sw});
}

}  // namespace

void VaeEncoder::clear() {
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

void VaeEncoder::load(const std::string& weights_path) {
  clear();
  auto [raw, meta] = mx::load_safetensors(weights_path);
  std::unordered_map<std::string, mx::array> sd;
  std::unordered_map<std::string, mx::array> stats_fp32;
  sd.reserve(raw.size());
  for (auto& [k, v] : raw) {
    std::string ck = stripPref(k, "vae_encoder.");
    if (ck.find("per_channel_statistics.") == 0) {
      stats_fp32.emplace(ck, mx::astype(v, mx::float32));
    }
    sd.emplace(std::move(ck), mx::astype(v, mx::bfloat16));
  }
  raw.clear();

  auto loadConv = [&](const std::string& p) -> Conv3dW {
    Conv3dW c;
    c.weight = req(sd, p + ".conv.weight");
    c.bias = req(sd, p + ".conv.bias");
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

  std::string mean_k = stats_fp32.count("per_channel_statistics._mean_of_means")
                           ? "per_channel_statistics._mean_of_means"
                           : "per_channel_statistics.mean_of_means";
  std::string std_k = stats_fp32.count("per_channel_statistics._std_of_means")
                          ? "per_channel_statistics._std_of_means"
                          : "per_channel_statistics.std_of_means";
  mean_of_means_ = mx::reshape(req(stats_fp32, mean_k), {1, 1, 1, 1, 128});
  std_of_means_ = mx::reshape(req(stats_fp32, std_k), {1, 1, 1, 1, 128});

  // Evaluate all encoder weights once so they stay resident (only 0.64 GB!)
  std::vector<mx::array> all;
  auto pushC = [&](const Conv3dW& c) { all.push_back(c.weight); all.push_back(c.bias); };
  auto pushS = [&](const std::vector<ResBlockW>& st) {
    for (const auto& r : st) { pushC(r.conv1); pushC(r.conv2); }
  };
  pushC(conv_in_);
  pushS(stage0_); pushC(down1_.conv);
  pushS(stage2_); pushC(down3_.conv);
  pushS(stage4_); pushC(down5_.conv);
  pushS(stage6_); pushC(down7_.conv);
  pushS(stage8_);
  pushC(conv_out_);
  all.push_back(mean_of_means_);
  all.push_back(std_of_means_);
  mx::eval(all);
  loaded_ = true;
}

mx::array VaeEncoder::runCausalConv3d(const mx::array& x, const Conv3dW& c) const {
  // EVERY Conv3dBlock in VideoEncoder has kernel_size=3, causal=True:
  // Replicate frame 0 twice at front (tk - 1 = 2) + symmetric zero spatial pad (1 on H, W).
  int B = x.shape(0), H = x.shape(2), W = x.shape(3), C = x.shape(4);
  mx::array f0 = mx::slice(x, {0, 0, 0, 0, 0}, {B, 1, H, W, C});
  mx::array xp = mx::concatenate({f0, f0, x}, 1);
  // Spatial zero padding (0,0) on B, T, C; (1,1) on H, W via conv3d padding=(0, 1, 1)!
  mx::array y = mx::conv3d(xp, c.weight, {1, 1, 1}, {0, 1, 1}, {1, 1, 1}, 1);
  return mx::add(y, c.bias);
}

mx::array VaeEncoder::runResBlock(const mx::array& x, const ResBlockW& rb) const {
  mx::array h = runCausalConv3d(fusedPixelNormSilu(x), rb.conv1);
  h = runCausalConv3d(fusedPixelNormSilu(h), rb.conv2);
  return mx::add(h, x);
}

mx::array VaeEncoder::runDownsample(const mx::array& x, const DownsampleW& ds) const {
  mx::array cur = x;
  // Exact match to sampling.py:219-220: prepend 1 extra copy of frame 0 when stride[0] == 2
  // BEFORE both the skip space_to_depth and self.conv (which then prepends 2 more).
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
  mx::array x_conv = spaceToDepth(runCausalConv3d(cur, ds.conv), ds.stride);
  return mx::add(x_conv, x_in);
}

mx::array VaeEncoder::encodeSingle(const mx::array& pixels_bfhwc) const {
  mx::array x = mx::astype(pixels_bfhwc, mx::bfloat16);
  x = patchifySpatial4(x);
  x = runCausalConv3d(x, conv_in_);
  mx::eval(x);
  for (const auto& rb : stage0_) {
    x = runResBlock(x, rb);
    mx::eval(x);
  }
  x = runDownsample(x, down1_);
  mx::eval(x);
  for (const auto& rb : stage2_) {
    x = runResBlock(x, rb);
    mx::eval(x);
  }
  x = runDownsample(x, down3_);
  mx::eval(x);
  for (const auto& rb : stage4_) {
    x = runResBlock(x, rb);
    mx::eval(x);
  }
  x = runDownsample(x, down5_);
  for (const auto& rb : stage6_) x = runResBlock(x, rb);
  mx::eval(x);
  x = runDownsample(x, down7_);
  for (const auto& rb : stage8_) x = runResBlock(x, rb);

  x = runCausalConv3d(fusedPixelNormSilu(x), conv_out_);
  // Keep first 128 channels (mean), discard channel 128 (log_var/dummy); normalize strictly in FP32
  int B = x.shape(0), F = x.shape(1), H = x.shape(2), W = x.shape(3);
  x = mx::slice(x, {0, 0, 0, 0, 0}, {B, F, H, W, 128});
  x = mx::astype(
      mx::divide(mx::subtract(mx::astype(x, mx::float32), mean_of_means_), std_of_means_),
      mx::bfloat16);
  // BFHWC -> BCFHW
  return mx::transpose(x, {0, 4, 1, 2, 3});
}

mx::array VaeEncoder::encode(const mx::array& pixels_bfhwc) const {
  if (!loaded_) throw std::runtime_error("VaeEncoder not loaded");
  if (pixels_bfhwc.ndim() != 5 || pixels_bfhwc.shape(4) != 3) {
    throw std::invalid_argument("VaeEncoder expects (B, F, H, W, 3) pixels");
  }
  int B = pixels_bfhwc.shape(0);
  int F = pixels_bfhwc.shape(1);
  int H = pixels_bfhwc.shape(2);
  int W = pixels_bfhwc.shape(3);
  if (B <= 0 || F <= 0 || H <= 0 || W <= 0 || (H % 32) != 0 || (W % 32) != 0 || ((F - 1) % 8) != 0) {
    throw std::invalid_argument("VaeEncoder requires H%32==0, W%32==0, and (F-1)%8==0");
  }
  // Spatial tiling guard for large multi-frame HD/4K chunks (> 35M pixel-frames, e.g. > 40f at
  // 1216x704 or > 17f at 1920x1088): overlapping 768px spatial tiles (only 2 tiles at 1216x704)
  // with zeroed interior border latent cells (eliminates Conv3d zero-padding border leakage,
  // matching tiling.py) and exact per-neighbor overlap ramps. With per-ResBlock eval in
  // encodeSingle, 33f HD runs untiled in ~4s and 73f+ HD stays well below 45 GB total peak.
  const int64_t vol = static_cast<int64_t>(F) * H * W;
  if (vol <= 35000000LL || (H <= 768 && W <= 768)) {
    mx::array out = encodeSingle(pixels_bfhwc);
    mx::eval(out);
    return out;
  }

  const int tile_px = 768;
  const int overlap_px = 128;
  const int stride_px = tile_px - overlap_px;  // 640 (multiple of 32!)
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

  // Build exact 1D latent tile ramp: zero out outermost interior border cell (Conv3d pad corruption)
  // and ramp smoothly over actual per-neighbor overlap [1 .. actual_ov-1].
  auto buildTileWeights1D = [](int tl, int ov_left, int ov_right) {
    std::vector<float> w(tl, 1.0f);
    if (ov_left > 0) {
      w[0] = 0.0f;  // discard zero-padded outer cell completely
      int span = std::min(ov_left, tl);
      for (int k = 1; k < span; ++k) {
        w[k] = static_cast<float>(k) / static_cast<float>(span);
      }
    }
    if (ov_right > 0) {
      w[tl - 1] = 0.0f;  // discard zero-padded outer cell completely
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
        for (int c = 0; c < tlw; ++c) m2d[r * tlw + c] = wy[r] * wx[c];
      }
      mx::array mask(m2d.data(), {1, 1, 1, tlh, tlw}, mx::float32);

      mx::array sub = mx::slice(pixels_bfhwc, {0, 0, y0, x0, 0}, {B, F, y1, x1, 3});
      mx::array lat_tile = mx::astype(encodeSingle(sub), mx::float32);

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
  return out;
}

}  // namespace ltxag
