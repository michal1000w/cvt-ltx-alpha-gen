#pragma once

#include <mlx/mlx.h>

#include <string>
#include <vector>

#include "ltxvfx/dit.h"
#include "ltxvfx/types.h"
#include "ltxvfx/vae_decoder.h"
#include "ltxvfx/vae_encoder.h"

namespace ltxvfx {

namespace mx = mlx::core;

class VfxSuiteEngine {
 public:
  explicit VfxSuiteEngine(const EngineConfig& config, const EmitFn& emit = nullptr);
  ~VfxSuiteEngine() = default;

  // Hot-switch task / LoRA / embeddings / strength without reloading the 14.6 GB base DiT
  // (when in Unfused mode and model_dir/precision/lora_mode match)!
  void switchTaskAdapter(
      VfxTask task,
      const std::string& lora_path,
      const std::string& embeddings_path,
      float lora_strength,
      const EmitFn& emit = nullptr);

  // Run all chunks in a JobRequest, writing <out_prefix>_<i>.bin (3-ch FP16 RGB [0, 1])
  // and emitting progress events matching the resident socket protocol.
  std::vector<ChunkTiming> runJob(const JobRequest& req, const EmitFn& emit);

  void unloadTransformer();
  void unloadAll();

  const VfxVaeEncoder& encoder() const { return vae_encoder_; }
  const VfxVaeDecoder& decoder() const { return vae_decoder_; }
  const VfxVideoDit& dit() const { return dit_; }
  const mx::array& promptEmbeddings() const { return prompt_embeds_; }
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
  std::string resolveEmbeddingsPath(VfxTask task, const std::string& explicit_path) const;

  EngineConfig config_;
  std::string device_name_;
  size_t working_set_bytes_ = 0;

  mx::array prompt_embeds_{0.0f};
  VfxVaeEncoder vae_encoder_;
  VfxVaeDecoder vae_decoder_;
  VfxVideoDit dit_;
};

}  // namespace ltxvfx
