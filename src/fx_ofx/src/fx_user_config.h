#pragma once

#include <string>

namespace ltxfx_ofx {

std::string defaultFxModelDir();
std::string defaultFxCacheDir();
std::string readSavedFxModelDir();
std::string readSavedFxCacheDir();
void saveFxUserConfig(const std::string& model_dir, const std::string& cache_dir);

// Verifies all native LTX-2.5 weights required by LTX-FX are installed locally (zero downloads).
bool fxModelsReady(const std::string& model_dir, std::string* missing_reason = nullptr);

}  // namespace ltxfx_ofx
