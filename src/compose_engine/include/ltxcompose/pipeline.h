#pragma once

#include <mlx/mlx.h>

#include <string>
#include <vector>

#include "ltxcompose/dit.h"
#include "ltxcompose/types.h"
#include "ltxcompose/vae_decoder.h"
#include "ltxcompose/vae_encoder.h"

namespace ltxcompose {

namespace mx = mlx::core;

class ComposeEngine {
 public:
  explicit ComposeEngine(const EngineConfig& config, const EmitFn& emit = nullptr);
  ~ComposeEngine() = default;

  std::vector<ComposeChunkReport> runJob(
      const ComposeRunRequest& req,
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

  EngineConfig config_;
  std::string device_name_;
  size_t working_set_bytes_ = 0;

  std::string loaded_embeddings_key_;
  mx::array prompt_embeds_{0.0f};
  ComposeVaeEncoder vae_encoder_;
  ComposeVaeDecoder vae_decoder_;
  ComposeVideoDit dit_;
};

}  // namespace ltxcompose
