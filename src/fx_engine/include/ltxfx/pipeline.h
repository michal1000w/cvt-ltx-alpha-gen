#pragma once

#include <mlx/mlx.h>

#include <string>
#include <vector>

#include "ltxfx/dit.h"
#include "ltxfx/types.h"
#include "ltxfx/vae_decoder.h"
#include "ltxfx/vae_encoder.h"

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

  EngineConfig config_;
  std::string device_name_;
  size_t working_set_bytes_ = 0;

  std::string loaded_embeddings_key_;
  mx::array prompt_embeds_{0.0f};
  std::string loaded_uncond_key_;
  mx::array uncond_embeds_{0.0f};
  FxVaeEncoder vae_encoder_;
  FxVaeDecoder vae_decoder_;
  FxVideoDit dit_;
};

}  // namespace ltxfx
