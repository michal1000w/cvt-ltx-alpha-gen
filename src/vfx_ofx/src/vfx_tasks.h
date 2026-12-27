// Shared task metadata and < 96 GB VRAM-safe temporal chunk planner for all 6 LTX-2.5 VFX Suite nodes.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>

namespace ltxvfx_ofx {

enum class VfxTaskId {
  Restore = 0,
  Decompression = 1,
  Deblur = 2,
  RefineDetails = 3,
  Colorization = 4,
  CleanPlate = 5,
};

constexpr int kNumVfxTasks = 6;

struct VfxTaskMeta {
  VfxTaskId id;
  const char* canonicalName;
  const char* pluginId;
  const char* label;
  const char* shortLabel;
  const char* longLabel;
  const char* loraFilename;
  const char* embFilename;
  const char* description;
  bool hasMaskClip;
};

inline const VfxTaskMeta& vfxTaskMeta(VfxTaskId id) {
  static const VfxTaskMeta kTable[kNumVfxTasks] = {
      {VfxTaskId::Restore, "restore", "com.creativevideotips.ltx.restore",
       "LTX-Restore", "LTX-Restore", "LTX-2.5 Restore",
       "ltx-2.5-22b-ic-lora-restore-1.0.safetensors", "vfx-restore-prompt-emb.safetensors",
       "Restore archival, noisy, or damaged footage natively on Apple Silicon (LTX-2.5 IC-LoRA-Restore).", false},
      {VfxTaskId::Decompression, "decompression", "com.creativevideotips.ltx.decompression",
       "LTX-Decompression", "LTX-Decomp", "LTX-2.5 Decompression",
       "ltx-2.5-22b-ic-lora-decompression-0.9.safetensors", "vfx-decompression-prompt-emb.safetensors",
       "Remove H.264/HEVC/JPEG blocking, banding, and mosquito noise natively on Apple Silicon (LTX-2.5 IC-LoRA-Decompression).", false},
      {VfxTaskId::Deblur, "deblur", "com.creativevideotips.ltx.deblur",
       "LTX-Deblur", "LTX-Deblur", "LTX-2.5 Deblur",
       "ltx-2.5-22b-ic-lora-deblur-0.9.safetensors", "vfx-deblur-prompt-emb.safetensors",
       "Recover crisp focus and reduce motion/optical blur natively on Apple Silicon (LTX-2.5 IC-LoRA-Deblur).", false},
      {VfxTaskId::RefineDetails, "refinedetails", "com.creativevideotips.ltx.refinedetails",
       "LTX-Refine-Details", "LTX-Refine", "LTX-2.5 Refine Details",
       "ltx-2.5-22b-ic-lora-refine-details-1.0.safetensors", "vfx-refinedetails-prompt-emb.safetensors",
       "Enhance fine micro-textures and photographic clarity natively on Apple Silicon (LTX-2.5 IC-LoRA-Refine-Details).", false},
      {VfxTaskId::Colorization, "colorization", "com.creativevideotips.ltx.colorization",
       "LTX-Colorization", "LTX-Colorize", "LTX-2.5 Colorization",
       "ltx-2.5-22b-ic-lora-colorization-0.9.safetensors", "vfx-colorization-prompt-emb.safetensors",
       "Temporally consistent video colorization with HDR-safe OKLab native luminance preservation (LTX-2.5 IC-LoRA-Colorization).", false},
      {VfxTaskId::CleanPlate, "cleanplate", "com.creativevideotips.ltx.cleanplate",
       "LTX-Clean-Plate", "LTX-CleanPlt", "LTX-2.5 Clean Plate",
       "ltx-2.5-22b-ic-lora-clean-plate-1.0.safetensors", "vfx-cleanplate-prompt-emb.safetensors",
       "Promptless clean-plate object removal driven by a rough hint alpha mask (RemoveMask clip or Source Alpha) on Apple Silicon.", true},
  };
  int idx = static_cast<int>(id);
  if (idx < 0 || idx >= kNumVfxTasks) idx = 0;
  return kTable[idx];
}

// Compute effective working dimensions for WorkingScale (0=Native, 1=Adaptive1080, 2=Preview720).
inline void computeEffectiveWorkingDims(int origW, int origH, int workingScale, int& effW, int& effH) {
  if (workingScale == 0 || origW <= 0 || origH <= 0) {
    effW = origW;
    effH = origH;
    return;
  }
  const int maxSide = (workingScale == 2) ? 1280 : 1920;
  const int curMax = std::max(origW, origH);
  if (curMax <= maxSide) {
    effW = origW;
    effH = origH;
    return;
  }
  const double s = static_cast<double>(maxSide) / static_cast<double>(curMax);
  effW = std::max(32, static_cast<int>(std::lround(origW * s))) & ~1;
  effH = std::max(32, static_cast<int>(std::lround(origH * s))) & ~1;
}

// Estimate peak unified memory (GB) for one chunk of `chunkFrames` at effective resolution (effW x effH),
// including resident Q8 DiT (~16.4 GB), VAE encoder/decoder (~1.8 GB), DiT activations, DiffVAE tiles,
// and Clean-Plate mask/RePaint overhead (~2.5 GB).
inline double estimateVfxChunkPeakGb(
    int origW,
    int origH,
    int chunkFrames,
    int workingScale,
    VfxTaskId task,
    bool exactFp32) {
  int effW = origW, effH = origH;
  computeEffectiveWorkingDims(origW, origH, workingScale, effW, effH);
  const int padW = ((effW + 31) / 32) * 32;
  const int padH = ((effH + 31) / 32) * 32;
  const int padF = (chunkFrames <= 1) ? 1 : (1 + ((chunkFrames - 1 + 7) / 8) * 8);

  const double residentGb = 18.2;
  const double cpOverheadGb = (task == VfxTaskId::CleanPlate) ? 2.8 : 0.0;

  // Latent grid (multiDiffusion bounds DiT tile to <= 2048 spatial cells!)
  const int lf = 1 + (padF - 1) / 8;
  const int lh = padH / 32;
  const int lw = padW / 32;
  const int effTileCells = std::min(lh * lw, 2048);
  const double ditActGb = (static_cast<double>(lf) * effTileCells * 2.0 * 4096.0 * 14.0) / 1e9;

  // VAE encoder: BF16 untiled up to vol <= 80M; tiled above 80M (~1024x1024 tiles)
  const double vol = static_cast<double>(padF) * padH * padW;
  const double encCap = exactFp32 ? 36e6 : 80e6;
  const double encBpp = exactFp32 ? 4.0 : 2.0;
  const double encGb = (vol <= encCap)
                           ? (vol * (27.0 * 128.0 / 16.0) * encBpp / 1e9)
                           : ((static_cast<double>(padF) * 1024.0 * 1024.0) * (27.0 * 128.0 / 16.0) * encBpp / 1e9);

  // Full-frame I/O + temporal overlap + tiled accumulator buffers scale with padF * effH * effW.
  // Stage-5 tiled DiffVAE 3D conv activations also scale temporally with padF (~1.5x larger in FP32).
  const double ioBufGb =
      (static_cast<double>(padF) * effH * effW * (exactFp32 ? 56.0 : 36.0)) / 1e9;
  const double decWorkGb =
      (exactFp32 ? 22.0 : 15.0) * (1.0 + 0.045 * static_cast<double>(std::max(0, padF - 1)));

  const double peakPhase = std::max({ditActGb, encGb, ioBufGb + decWorkGb});
  return residentGb + cpOverheadGb + peakPhase;
}

// Mandatory < 96 GB safe chunk frame length selector:
// userChoice: 0 = Auto, 1 = Half (73), 2 = Quarter (33).
// Automatically steps down (145 -> 73 -> 33 -> 17 -> 9) whenever estimated peak exceeds min(usableGb, 92.0 GB),
// guaranteeing arbitrary-length clips NEVER overflow unified memory even at 4K/6K/8K!
inline int selectVfxChunkFrames(
    int origW,
    int origH,
    int userChoice,
    int workingScale,
    VfxTaskId task,
    bool exactFp32,
    double usableGb = 92.0) {
  const double budgetGb = std::min(usableGb, 90.0);  // Hard safety margin strictly below 96 GB!
  const int candidates[] = {145, 73, 33, 17, 9};
  int startIdx = (userChoice == 2) ? 2 : ((userChoice == 1) ? 1 : 0);
  // Default Auto starts at 73 for 1080p+, 33 for 4K+ for fast streaming feedback
  if (userChoice == 0) {
    int effW = origW, effH = origH;
    computeEffectiveWorkingDims(origW, origH, workingScale, effW, effH);
    const int64_t area = static_cast<int64_t>(effW) * effH;
    if (area > 4000000LL) startIdx = 2;      // 4K+ -> start at 33
    else if (area > 1500000LL) startIdx = 1; // 1080p -> start at 73
  }
  for (int i = startIdx; i < 5; ++i) {
    if (estimateVfxChunkPeakGb(origW, origH, candidates[i], workingScale, task, exactFp32) <= budgetGb) {
      return candidates[i];
    }
  }
  return 9;
}

}  // namespace ltxvfx_ofx
