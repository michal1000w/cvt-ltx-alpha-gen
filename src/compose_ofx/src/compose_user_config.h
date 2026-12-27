#pragma once

#include <string>

namespace ltxcompose_ofx {

std::string defaultComposeModelDir();
std::string defaultComposeCacheDir();
std::string readSavedComposeModelDir();
std::string readSavedComposeCacheDir();
void saveComposeUserConfig(const std::string& model_dir, const std::string& cache_dir);
bool composeModelsReady(const std::string& model_dir, std::string* missing_reason = nullptr);

}  // namespace ltxcompose_ofx
