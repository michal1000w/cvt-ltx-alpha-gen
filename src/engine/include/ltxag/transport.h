#pragma once

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace ltxag {

// Exact match to src/ofx/src/transport.h and src/worker/ltxag_worker/transport.py:
// 24-byte little-endian header: magic[4], version(u32)=1, width(u32), height(u32), frames(u32), channels(u32).
constexpr uint32_t kTransportVersion = 1;
constexpr char kInMagic[4] = {'L', 'T', 'X', 'A'};
constexpr char kOutMagic[4] = {'L', 'T', 'X', 'M'};

struct TransportHeader {
  char magic[4];
  uint32_t version;
  uint32_t width;
  uint32_t height;
  uint32_t frames;
  uint32_t channels;
};
static_assert(sizeof(TransportHeader) == 24, "TransportHeader must be 24 bytes");

struct FrameBuffer {
  int frames = 0;
  int height = 0;
  int width = 0;
  int channels = 0;
  // Row-major top-down float32 [frames, height, width, channels]
  std::vector<float> data;
};

// Path safety validation matching ltx_worker.py:args_safe() & mlx_engine.py:289
bool isSafeStagedPath(const std::string& path);

// Read header + frame slice [start, start + count) from an LTXA float16 binary file.
FrameBuffer readFramesRange(const std::string& path, int start, int count);

// Write [frames, height, width] float32 matte as LTXM float16 binary file (atomic tmp + rename).
void writeMattes(const std::string& path, const float* matte, int frames, int height, int width);

// Compute SHA-1 fingerprint (first 12 hex chars) of raw RGB uint16 payload for logging.
std::string computeRgbFingerprint(const std::string& path, int start, int count);

// Exact port of src/worker/ltxag_worker/padding.py:
std::vector<int> holdIndices(int n, int hold);
std::vector<int> heldOutputIndices(int n, int hold);

// Spatial padding to multiple of 32 (symmetric reflect-like? No: check padding.py exact mode!).
struct SpatialPadInfo {
  int top = 0;
  int bottom = 0;
  int left = 0;
  int right = 0;
  int pad_h = 0;
  int pad_w = 0;
};

SpatialPadInfo computeSpatialPad(int h, int w, int mult = 32);
int computeTemporalPad(int n);  // smallest 8k+1 >= n

// Pad [n, h, w, c] spatially (edge replicate) and temporally (last-frame repeat).
std::vector<float> padSpatial(const float* src, int n, int h, int w, int c, const SpatialPadInfo& pad);
std::vector<float> padTemporal(const float* src, int n, int h, int w, int c, int target_n);

// Crop [pad_n, pad_h, pad_w] single-channel matte back to [n, h, w] clamped to [0, 1].
std::vector<float> cropMatte(const float* src, int pad_h, int pad_w, int n, int top, int left, int h, int w);

// Exact area downsample of guide [f, h, w] -> [1, (1 + (f-1)/8) * (h/32) * (w/32)]
// Matching mlx_engine.py:latent_guide_mask (32x32 spatial, causal 1 + 8n temporal).
std::vector<float> latentGuideMask(const float* guide, int f, int h, int w);

// Leading/trailing blank-frame trimming for guided chunks:
// Returns {first_active, last_active_exclusive}. If all frames are blank (<= 0), returns {0, 0}.
std::pair<int, int> findActiveGuideRange(const float* guide, int n, int h, int w, float eps = 1e-6f);

// Compute adaptive DiT target dimensions (multiple of 32, preserving aspect ratio).
// Returns {dit_h, dit_w}. If max_pixels == 0 or h*w <= max_pixels, returns {h, w}.
std::pair<int, int> computeAdaptiveDitDims(int pad_h, int pad_w, int64_t max_pixels);

}  // namespace ltxag
