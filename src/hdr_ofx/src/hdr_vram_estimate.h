#pragma once

namespace ltxhdr_ofx {

struct HdrVramNeed {
  double gb = 0.0;
  int padW = 0;
  int padH = 0;
  int modelFrames = 0;
  bool usesMultiDiffusion = false;
  bool usesTiledDecode = false;
  bool overBudget96GB = false;
};

// Calibrated to empirical Apple Silicon M3 Ultra MLX 0.33.0 ltxhdr_engine measurements:
// - Resident video-only Q8 DiT + BF16 Unfused LoRA + VAE encoder + DiffVAE decoder ~18.5 GB
// - FP32 untiled VAE encoder scales linearly with Mpx * frames (up to 4K)
// - MultiDiffusion (>2.2 Mpx or >2048px) & Stage 4+5 Tiled DiffVAE bound peak activation memory
//   strictly below 96 GB even at 4K/6K/8K!
HdrVramNeed estimateHdrVramNeed(
    int width,
    int height,
    int chunkFrames,
    bool highQualityHold2x,
    bool exactFp32Vae);

}  // namespace ltxhdr_ofx
