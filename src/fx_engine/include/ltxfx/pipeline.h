#pragma once

#include <mlx/mlx.h>

#include <string>
#include <vector>

#include "ltxfx/dit.h"
#include "ltxfx/types.h"
#include "ltxfx/vae_decoder.h"
#include "ltxfx/vae_encoder.h"

#include "ltxfx/region_canvas.h"
#include "ltxfx/transport.h"

namespace ltxfx {

namespace mx = mlx::core;

class FxEngine {
 public:
  explicit FxEngine(const EngineConfig& config, const EmitFn& emit = nullptr);
  ~FxEngine() = default;

  std::vector<FxChunkReport> runJob(
      const FxRunRequest& req,
      const EmitFn& emit = nullptr,
      const CancelFn& is_cancelled = nullptr);

  void unloadTransformer();
  void unloadAll();
  bool transformerLoaded() const { return dit_.loaded(); }

  const std::string& deviceName() const { return device_name_; }
  size_t workingSetBytes() const { return working_set_bytes_; }
  double currentVramGb() const;

 private:
  void ensureDitLoaded(const EmitFn& emit);
  void ensureVaesLoaded();
  std::string resolveVaeDecoderPath() const;

  // MaskedRegion jobs: one canvas and one camera track per clip; latents are handed from chunk to chunk.
  struct RegionJob {
    bool active = false;
    bool invert = false;
    bool edit_source = false;
    float sigma_start = 1.0f;
    int rep_tokens = 1024;
    MotionTrackResult track;
    RegionCanvas canvas;
    mx::array prev_latent{0.0f};
    mx::array prev_plate{0.0f};  // source edits: the untouched clip's latents of the same chunk
    std::vector<float> prev_shared_frame;
    int prev_start = -1;
  };
  RegionJob planRegionJob(
      const FxRunRequest& req, const TransportHeader& hdr, int work_h, int work_w, bool invert, float sigma_start,
      const EmitFn& emit, const CancelFn& is_cancelled) const;
  void runRegionChunk(
      const FxRunRequest& req, RegionJob& job, size_t ci, SplitFrameChunk& data, FxChunkReport& rep, const EmitFn& emit,
      const CancelFn& is_cancelled);

  EngineConfig config_;
  std::string device_name_;
  size_t working_set_bytes_ = 0;

  std::string loaded_embeddings_key_;
  mx::array prompt_embeds_{0.0f};
  std::string loaded_uncond_key_;
  mx::array uncond_embeds_{0.0f};
  std::string loaded_source_key_;
  mx::array source_embeds_{0.0f};
  FxVaeEncoder vae_encoder_;
  FxVaeDecoder vae_decoder_;
  FxVideoDit dit_;
};

}  // namespace ltxfx
