#pragma once

#include <cstddef>
#include <vector>

#include "ltxfx/motion_lock.h"

namespace ltxfx {

// Axis-aligned rectangle in anchor-frame pixels (equal to frame pixels when the camera is not tracked).
struct CanvasRect {
  double x0 = 0.0, y0 = 0.0, x1 = 0.0, y1 = 0.0;
  double w() const { return x1 - x0; }
  double h() const { return y1 - y0; }
  bool valid() const { return x1 > x0 && y1 > y0; }
  void include(double x, double y);
};

// One working canvas for a whole MaskedRegion clip. It may reach past the frame so generated pixels at the frame border
// always have surroundings: neither the VAE border nor the stitch fade ever lands inside the picture.
struct RegionCanvas {
  CanvasRect box;
  int work_h = 0;  // multiple of 32
  int work_w = 0;  // multiple of 32
  int orig_h = 0;
  int orig_w = 0;
  bool zoomed = false;
  double scale() const { return work_w / box.w(); }
  bool valid() const { return box.valid() && work_h > 0 && work_w > 0; }
};

struct RegionCanvasLimits {
  int full_work_h = 0;  // working resolution of the full frame
  int full_work_w = 0;
  int max_side = 0;     // 0 = unlimited
  double max_pixels = 0.0;
};

inline constexpr int kCanvasOverscanWorkPx = 32;
// The host composites the result with its own expanded and feathered matte, non-zero up to 32 px past the expansion.
inline constexpr int kHostMatteReachPx = 34;

// Pixels around the mask that the canvas must contain: the host matte plus room for the engine matte to fall off.
inline double canvasMaskPad(int guide_expand_px) { return (guide_expand_px > 0 ? guide_expand_px : 0) + kHostMatteReachPx + 24.0; }

// Grow `bounds` by the active mask (> 2%) of each frame, padded in frame pixels and mapped to canvas space.
// Sets `*horizon_risk = true` if any padded corner approaches the projective vanishing line (w <= 0.35).
void accumulateCanvasMaskBounds(
    const float* mask_fhw, int frames, int chunk_start, int h, int w, bool invert, double pad, const MotionTrackResult& track,
    CanvasRect& bounds, bool* horizon_risk = nullptr);

RegionCanvas planRegionCanvas(
    const CanvasRect& padded_bounds, int orig_h, int orig_w, double pad, double magnify, const RegionCanvasLimits& limits);

// Resample frames onto the canvas (Catmull-Rom, per-pixel footprint-scaled, clamped to its neighbours so it cannot ring).
// Canvas pixels outside a frame (or past the vanishing line) are taken from the nearest frame of the same shot that saw them,
// else mirrored (mask: extended).
std::vector<float> framesToCanvas(
    const float* src, int frames, int chunk_start, int channels, const RegionCanvas& canvas, const MotionTrackResult& track);

// How far (canvas pixels) the scene at the canvas centre moves on the canvas from frame `from` to frame `to`.
// False when a cut lies between the two frames or a projective cheirality check fails.
bool sceneShiftOnCanvas(const RegionCanvas& canvas, const MotionTrackResult& track, int from, int to, double& dx, double& dy);

// How much an edit really changed the plate, 0..1 per canvas position (gh x gw per frame): compares both canvases by level and
// by structure, relative to what the video codec alone does to that texture. Also stores the codec-matched, tracking-matched
// low-frequency perceptual delta `low_delta` (gh x gw x 3 per frame) so canvasToFrames never leaks VAE tone bias or creates
// tracking-slip edge dipoles onto the native plate.
struct EditGate {
  int h = 0, w = 0, step = 1;
  std::vector<float> open;       // F * gh * gw: 1 = the generated picture, 0 = the plate's own pixels
  std::vector<float> soft;       // F * gh * gw: 1 = faint outer part of an effect: also take over small broad changes
  std::vector<float> low_delta;  // F * gh * gw * 3: blurred gammaOf(gen) - gammaOf(ref_plate) on canvas grid
};
EditGate editGate(const float* gen, const float* plate, int frames, const RegionCanvas& canvas, int trim_leading = 0);

// Composite canvas frames back into the untouched native frames. `matte_fhw` is 1 where the result fully replaces the plate.
// With a `gate` (see editGate), areas the edit left alone keep the plate's own pixels + clean canvas-matched low_delta.
void canvasToFrames(
    float* native_rgb, const float* canvas_rgb, const float* matte_fhw, int frames, int chunk_start, const RegionCanvas& canvas,
    const MotionTrackResult& track, const EditGate* gate = nullptr);

}  // namespace ltxfx
