#pragma once

#include <mlx/mlx.h>

namespace ltxag {

namespace mx = mlx::core;

// Catmull-Rom bicubic spatial resize on Metal GPU.
// Input:  (F, H, W, C) float32 (C >= 1)
// Output: (F, out_h, out_w, C) float32, optionally clamped to [0, 1].
mx::array resizeBicubicMetal(
    const mx::array& src_fhwc,
    int out_h,
    int out_w,
    bool clamp_unit = true);

// Area-preserving spatial downscale on Metal GPU (never drops thin 1-2px alpha hints).
// Input:  (F, H, W, C) float32
// Output: (F, out_h, out_w, C) float32
mx::array resizeAreaDownscaleMetal(
    const mx::array& src_fhwc,
    int out_h,
    int out_w);

// Edge-localized, contrast-gated, motion-gated 3-frame temporal 3x3 RGB Guided Filter.
// rgb_full:    (F, H, W, 3) float32 in [0, 1]
// coarse_matte: (F, h_c, w_c) float32 in [0, 1]
// Returns refined matte: (F, H, W) float32 strictly clamped to [0, 1].
// If (h_c == H && w_c == W), returns coarse_matte clamped to [0, 1] unchanged.
mx::array refineMatteWithGuidedFilter(
    const mx::array& rgb_full_fhw3,
    const mx::array& coarse_matte_fhw,
    int radius = 6,
    float eps = 5e-4f,
    int edge_radius = 8,
    float temporal_sigma = 0.04f,
    float contrast_thresh = 0.002f);

}  // namespace ltxag
