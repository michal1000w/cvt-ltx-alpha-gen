#include "hdr_vram_estimate.h"

#include <algorithm>

namespace ltxhdr_ofx {

namespace {

int padUp(int v, int m) {
  return ((v + m - 1) / m) * m;
}

int padTemporal(int f) {
  if (f <= 1) return 1;
  return ((f - 1 + 7) / 8) * 8 + 1;
}

}  // namespace

HdrVramNeed estimateHdrVramNeed(
    int width,
    int height,
    int chunkFrames,
    bool highQualityHold2x,
    bool exactFp32Vae) {
  HdrVramNeed n;
  n.padW = padUp(std::max(1, width), 32);
  n.padH = padUp(std::max(1, height), 32);
  int f_pad = padTemporal(std::max(1, chunkFrames));
  n.modelFrames = (highQualityHold2x && f_pad > 1) ? (2 * f_pad - 1) : f_pad;

  const double mpx = (static_cast<double>(n.padW) * static_cast<double>(n.padH)) / 1e6;
  n.usesMultiDiffusion = (mpx > 2.2) || (n.padW > 2048) || (n.padH > 2048);
  n.usesTiledDecode = (mpx > 2.2) || (n.padW > 2048) || (n.padH > 2048) || (n.modelFrames > 33);

  // Empirical M3 Ultra fit:
  //   540x960x9 (0.52 Mpx, 9f)   -> 22.8 GB
  //   1920x1080x1 (2.09 Mpx, 1f) -> 36.2 GB (AutoMixed), 43.6 GB (ExactFp32)
  //   1920x1080x9 (2.09 Mpx, 9f) -> 38.1 GB (AutoMixed)
  // Effective DiT/DiffVAE tile area is capped at ~2.1 Mpx when MultiDiffusion + Tiled DiffVAE activate.
  const double active_mpx = n.usesMultiDiffusion ? std::min(mpx, 2.25) : mpx;
  const double base_gb = 19.5;  // Q8 DiT + BF16 LoRA + VAE weights + MLX metal overhead
  const double vae_enc_gb = std::min(28.0, 0.24 * mpx * std::min(n.modelFrames, 33));
  const double dit_dec_gb = 7.2 * active_mpx + 0.14 * active_mpx * n.modelFrames + (exactFp32Vae ? 7.5 : 0.0);
  n.gb = base_gb + std::max(vae_enc_gb, dit_dec_gb);
  n.overBudget96GB = (n.gb > 92.0);
  return n;
}

}  // namespace ltxhdr_ofx
