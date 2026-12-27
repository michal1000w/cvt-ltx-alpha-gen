#pragma once

#include <mlx/mlx.h>

#include <string>
#include <vector>

#include "ltxhdr/dit.h"
#include "ltxhdr/types.h"
#include "ltxhdr/vae_decoder.h"
#include "ltxhdr/vae_encoder.h"

namespace ltxhdr {

namespace mx = mlx::core;

class Sdr2HdrEngine {
 public:
  explicit Sdr2HdrEngine(const EngineConfig& config, const EmitFn& emit = nullptr);
  ~Sdr2HdrEngine() = default;

  // Run all chunks in a JobRequest, writing <out_prefix>_<i>.bin (3-ch FP16 ACEScg)
  // and emitting progress events matching the resident socket protocol.
  std::vector<ChunkTiming> runJob(const JobRequest& req, const EmitFn& emit);

  void unloadTransformer();
  void unloadAll();

  const HdrVaeEncoder& encoder() const { return vae_encoder_; }
  const HdrVaeDecoder& decoder() const { return vae_decoder_; }
  const HdrVideoDit& dit() const { return dit_; }
  const mx::array& sceneEmbeddings() const { return scene_embeds_; }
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

  std::string resolveVaeDecoderPath() const;

  EngineConfig config_;
  std::string device_name_;
  size_t working_set_bytes_ = 0;

  mx::array scene_embeds_{0.0f};
  HdrVaeEncoder vae_encoder_;
  HdrVaeDecoder vae_decoder_;
  HdrVideoDit dit_;
};

}  // namespace ltxhdr
