#pragma once

#include <mlx/mlx.h>

#include <vector>

#include "ltxcompose/transport.h"
#include "ltxcompose/types.h"

namespace ltxcompose {

namespace mx = mlx::core;

// Temporally smoothed per-frame Stage-1 harmonization statistics (computed clip-wide in Pass 1!)
struct FrameHarmStats {
  bool has_fg = false;
  bool has_fg_stats = false;
  bool has_fg_bounds = false;
  float fg_l_p05 = 0.05f;
  float fg_l_med = 0.50f;
  float fg_l_p90 = 0.90f;
  float fg_a_med = 0.0f;
  float fg_b_med = 0.0f;
  float fg_chr_p75 = 0.08f;

  float bg_l_p05 = 0.05f;
  float bg_l_med = 0.50f;
  float bg_l_p90 = 0.90f;
  float bg_a_amb = 0.0f;
  float bg_b_amb = 0.0f;
  float bg_key_a = 0.0f;
  float bg_key_b = 0.0f;
  float bg_chr_p75 = 0.08f;

  // Normalized top-down FG vertical bounds [0, 1] for ground-only contact shadow ramp
  float fg_y_top_norm = 0.0f;
  float fg_y_bot_norm = 1.0f;
};

// Clip-Wide Pass 1: streams 1 frame at a time on <= 320px proxy, extracts robust BG/FG stats,
// and applies valid-frame-weighted Gaussian temporal smoothing (sigma_t = 3.0) across ALL frames!
std::vector<FrameHarmStats> computeClipWideHarmStats(
    const LtxcFrameReader& reader,
    const CancelFn& is_cancelled = nullptr);

// Pure helper exposed for unit testing: apply valid-frame-weighted temporal smoothing (sigma_t = 3.0)
void smoothClipHarmStats(std::vector<FrameHarmStats>& stats, float sigma_t = 3.0f);

// Stage-1 GPU Physics Pre-Harmonizer for a single frame (or small sub-batch) on Metal/MLX (MathMode::Safe):
//   - Edge spill decontamination (4-pass separable infill + optional green/blue chroma spill clamp)
//   - Safe OKLab exposure, contrast, black-floor, ambient+key white balance, saturation transfer
//   - Clean-BG 2D environmental light-field modulation (computed on <= 320px proxy!)
//   - Dual-scale optical light wrap (energy-conserving screen, zero dark sky halo)
//   - Ground-weighted contact shadow ONLY on lower 35% of FG bounding box
// Returns finite [0, 1] pre-harmonized RGB [H * W * 3] at (height, width).
std::vector<float> applyStage1FramePhysics(
    const float* bg_rgb_hw3,
    const float* fg_rgb_hw3,
    const float* alpha_hw,
    int height,
    int width,
    const FrameHarmStats& st,
    const ComposeParams& params);

// Asymmetric top-down 1/4-res 4x4 MAX-pool O(1) running-max dilation -> mirror pad -> causal 32x32 binary max-pool.
// Explicit top-down convention: downward shadow expansion samples iy in [y - R_down, y + R_up].
// Explicitly binarizes alpha > 0.05f BEFORE pooling/dilation so soft hair strands survive!
// Returns binary mask (1, 1, 1, lh, lw) for one frame (can be max-reduced per causal latent group!).
mx::array buildSingleFrameBinaryLatentMask(
    const float* alpha_hw,
    int work_h,
    int work_w,
    const SpatialPadInfo& sp,
    int r_x,
    int r_up,
    int r_down);

// Separable bilinear resize of a single frame (H, W, C) -> (dst_h, dst_w, C)
std::vector<float> resizeSingleFrameBilinear(
    const float* src_hwc,
    int src_h,
    int src_w,
    int channels,
    int dst_h,
    int dst_w);

}  // namespace ltxcompose
