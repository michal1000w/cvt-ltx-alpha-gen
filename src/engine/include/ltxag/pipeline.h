#pragma once

#include <mlx/mlx.h>

#include <atomic>
#include <string>
#include <vector>

#include "ltxag/dit.h"
#include "ltxag/types.h"
#include "ltxag/vae_decoder.h"
#include "ltxag/vae_encoder.h"

namespace ltxag {

namespace mx = mlx::core;

class AlphaGenEngine {
 public:
  explicit AlphaGenEngine(const EngineConfig& config, const EmitFn& emit = nullptr);
  ~AlphaGenEngine() = default;

  // Run all chunks in a JobRequest, writing <out_prefix>_<i>.bin and emitting progress events.
  std::vector<ChunkTiming> runJob(const JobRequest& req, const EmitFn& emit);

  // Release transformer weights (keeps encoder/decoder/embeddings or drops all).
  void unloadTransformer();
  void unloadAll();

  // Direct component access for unit/parity tests.
  const VaeEncoder& encoder() const { return vae_encoder_; }
  const VaeDecoder& decoder() const { return vae_decoder_; }
  const VideoOnlyDit& dit() const { return dit_; }
  const mx::array& videoEmbeddings() const { return video_embeds_; }
  const EngineConfig& config() const { return config_; }
  double workingSetGb() const { return static_cast<double>(working_set_bytes_) / (1024.0 * 1024.0 * 1024.0); }
  double currentVramGb() const;

  void ensureDitLoaded(const EmitFn& emit);

 private:
  ChunkTiming processChunk(
      const JobRequest& req,
      int chunk_idx,
      int total_chunks,
      const ChunkSpec& chunk,
      const EmitFn& emit);

  EngineConfig config_;
  std::string device_name_;
  size_t working_set_bytes_ = 0;

  mx::array video_embeds_{0.0f};
  VaeEncoder vae_encoder_;
  VaeDecoder vae_decoder_;
  VideoOnlyDit dit_;
};

}  // namespace ltxag
