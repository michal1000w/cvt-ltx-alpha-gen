#include "ltxcompose/pipeline.h"

#include <sys/stat.h>

#include <mlx/backend/metal/metal.h>
#include <mlx/memory.h>
#include <mlx/version.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <iomanip>
#include <sstream>
#include <stdexcept>

#include "ltxcompose/harmonizer.h"
#include "ltxcompose/metal_kernels.h"
#include "ltxcompose/transport.h"

namespace ltxcompose {

namespace {

namespace fs = std::filesystem;

double elapsedSec(std::chrono::steady_clock::time_point t0) {
  return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

std::string fmt2(double v) {
  std::ostringstream os;
  os << std::fixed << std::setprecision(2) << v;
  return os.str();
}

std::string fmt1(double v) {
  std::ostringstream os;
  os << std::fixed << std::setprecision(1) << v;
  return os.str();
}

void safeEmit(const EmitFn& emit, const std::string& k, const std::string& p) {
  if (emit) emit(k, p);
}

std::string makeFileStatKey(const std::string& path) {
  struct stat st {};
  if (::stat(path.c_str(), &st) != 0) return path;
  std::ostringstream os;
  os << path << "|" << st.st_dev << "|" << st.st_ino << "|" << st.st_size
     << "|" << st.st_mtimespec.tv_sec << "." << st.st_mtimespec.tv_nsec;
  return os.str();
}

}  // namespace

std::string ComposeEngine::resolveVaeDecoderPath() const {
  const fs::path root(config_.model_dir);
  const fs::path p1 = root / "vae_diffusion_decoder.safetensors";
  if (fs::exists(p1)) return p1.string();
  const fs::path p2 = root / "vae_decoder_av.safetensors";
  if (fs::exists(p2)) return p2.string();
  throw std::runtime_error(
      "Missing vae_diffusion_decoder.safetensors (or vae_decoder_av.safetensors) in " + config_.model_dir);
}

ComposeEngine::ComposeEngine(const EngineConfig& config, const EmitFn& emit) : config_(config) {
  if (!mx::metal::is_available()) {
    throw std::runtime_error("No Apple Metal GPU is available to MLX");
  }

  const auto& info = mx::device_info();
  if (auto it = info.find("device_name"); it != info.end() && std::holds_alternative<std::string>(it->second)) {
    device_name_ = std::get<std::string>(it->second);
  } else {
    device_name_ = "Apple Silicon GPU";
  }
  if (auto it = info.find("max_recommended_working_set_size");
      it != info.end() && std::holds_alternative<size_t>(it->second)) {
    working_set_bytes_ = std::get<size_t>(it->second);
  } else {
    working_set_bytes_ = size_t{32} << 30;
  }

  constexpr size_t kTwoGiB = size_t{2} << 30;
  mx::set_cache_limit(std::min<size_t>(kTwoGiB, working_set_bytes_ / size_t{16}));

  // Note: Defer heavy 27 GB DiT/VAE loading when keep_transformer == false (e.g. physics-only fast-path CLI!)
  if (config_.keep_transformer) {
    ensureVaesLoaded();
    ensureDitLoaded(emit);
  }
  mx::clear_cache();
  safeEmit(
      emit, "info",
      std::string("MLX ") + mx::version() + " C++ LTX-Compose engine (" + device_name_ +
          "); streaming 8K-safe Stage-1 physics + native LTX-2.5 Q8 low-sigma neural relighting");
}

void ComposeEngine::ensureVaesLoaded() {
  const fs::path root(config_.model_dir);
  if (!vae_encoder_.loaded()) {
    const fs::path enc_path = root / "vae_encoder.safetensors";
    if (!fs::exists(enc_path)) {
      throw std::runtime_error("Missing vae_encoder.safetensors in " + config_.model_dir);
    }
    vae_encoder_.load(enc_path.string());
  }
  if (!vae_decoder_.loaded()) {
    vae_decoder_.load(resolveVaeDecoderPath());
  }
}

void ComposeEngine::ensureDitLoaded(const EmitFn& emit) {
  if (dit_.loaded()) return;
  DitWeights w = loadComposeDitWeights(config_.model_dir, emit);
  dit_.setWeights(std::move(w));
  mx::clear_cache();
}

void ComposeEngine::unloadTransformer() {
  dit_.clear();
  mx::clear_cache();
}

void ComposeEngine::unloadAll() {
  dit_.clear();
  vae_encoder_.clear();
  vae_decoder_.clear();
  prompt_embeds_ = mx::array(0.0f);
  loaded_embeddings_key_.clear();
  mx::clear_cache();
}

double ComposeEngine::currentVramGb() const {
  return static_cast<double>(mx::get_active_memory() + mx::get_cache_memory()) /
         (1024.0 * 1024.0 * 1024.0);
}

std::vector<ComposeChunkReport> ComposeEngine::runJob(
    const ComposeRunRequest& req,
    const EmitFn& emit,
    const CancelFn& is_cancelled) {
  if (req.input_path.empty() || req.output_prefix.empty()) {
    throw std::invalid_argument("ComposeRunRequest requires input_path and output_prefix");
  }
  if (req.chunks.empty()) {
    throw std::invalid_argument("ComposeRunRequest requires at least one chunk");
  }

  const float sigma_start = resolveComposeStartSigma(req.params.harmonize_strength);
  const bool physics_only = (sigma_start <= 0.0f);

  if (!physics_only) {
    if (req.embeddings_path.empty()) {
      throw std::invalid_argument("ComposeRunRequest requires embeddings_path when harmonize_strength > 0.02");
    }
    ensureVaesLoaded();
    ensureDitLoaded(emit);
    const std::string emb_key = makeFileStatKey(req.embeddings_path);
    if (emb_key != loaded_embeddings_key_ || prompt_embeds_.ndim() < 2) {
      prompt_embeds_ = loadComposePromptEmbeddings(req.embeddings_path);
      loaded_embeddings_key_ = emb_key;
    }
  }

  LtxcFrameReader reader(req.input_path);
  const TransportHeader& hdr = reader.header();
  const int orig_h = static_cast<int>(hdr.height);
  const int orig_w = static_cast<int>(hdr.width);
  const auto [work_h, work_w] = computeEffectiveWorkingResolution(
      orig_h, orig_w, req.working_scale, config_.disable_min_floor_for_test);

  // Enforce < 96 GB chunk-length memory cap against hard_max (cannot be bypassed by daemon RPC!)
  const int max_safe_chunk = clampComposeChunkFrames(1024, work_h, work_w);
  for (const auto& ch : req.chunks) {
    if (ch.start < 0 || ch.length <= 0 || ch.length > max_safe_chunk) {
      throw std::invalid_argument(
          "Chunk start/length (" + std::to_string(ch.start) + ", " + std::to_string(ch.length) +
          ") exceeds safe unified-memory limit " + std::to_string(max_safe_chunk) +
          " for working resolution " + std::to_string(work_w) + "x" + std::to_string(work_h));
    }
    if (static_cast<uint64_t>(ch.start) + static_cast<uint64_t>(ch.length) > static_cast<uint64_t>(hdr.frames)) {
      throw std::invalid_argument("Chunk frame range exceeds input file length");
    }
  }

  // Clip-Wide Pass 1: streaming <=320px proxy stats + valid-frame-weighted global sigma_t=3.0 smoothing!
  // Guarantees bit-identical Stage-1 targets on every overlap frame across chunks (zero chunk seams!).
  safeEmit(emit, "info", "Pass 1: analyzing clip-wide background/foreground lighting & temporal smoothing...");
  const std::vector<FrameHarmStats> clip_stats = computeClipWideHarmStats(reader, is_cancelled);

  const SpatialPadInfo sp = computeSpatialPad(work_h, work_w, 32);
  const int lh = sp.pad_h / 32;
  const int lw = sp.pad_w / 32;
  const std::vector<float> sigmas = physics_only ? std::vector<float>{} : computeComposeSigmas(sigma_start, req.quality);
  const mx::Dtype enc_dtype = (req.vae_precision == VaePrecision::ExactFp32) ? mx::float32 : mx::bfloat16;

  // Stage-2 bin_mask_5d MUST be a strict superset of Stage-3's feathered interaction halo!
  const double sx = static_cast<double>(work_w) / std::max(1.0, static_cast<double>(orig_w));
  const double sy = static_cast<double>(work_h) / std::max(1.0, static_cast<double>(orig_h));
  const int base_halo = std::clamp(req.params.shadow_halo_px, 0, 192);
  const int base_feather = std::clamp(req.params.halo_feather_px, 0, 96);
  const int r_x = static_cast<int>(std::ceil((base_halo + base_feather) * sx));
  const int r_up = static_cast<int>(std::ceil((base_halo + base_feather) * sy));
  const int r_down = static_cast<int>(std::ceil((base_halo * 1.5 + base_feather) * sy));

  {
    std::ostringstream os;
    os << "LTX-Compose start: input=" << orig_w << "x" << orig_h << " (" << hdr.frames << "f)"
       << " work=" << work_w << "x" << work_h << " (pad " << sp.pad_w << "x" << sp.pad_h << ")"
       << (physics_only ? " mode=physics_only" : (" sigma0=" + fmt2(sigma_start) + " steps=" + std::to_string(sigmas.size() - 1)))
       << " halo=" << base_halo << "px chunks=" << req.chunks.size();
    safeEmit(emit, "info", os.str());
  }

  std::vector<ComposeChunkReport> reports;
  reports.reserve(req.chunks.size());
  SplitComposeFrame frame_buf;
  std::vector<float> bg_only_buf;

  for (size_t ci = 0; ci < req.chunks.size(); ++ci) {
    if (is_cancelled && is_cancelled()) throw std::runtime_error("cancelled");
    const ChunkSpec& ch = req.chunks[ci];
    const auto t_chunk0 = std::chrono::steady_clock::now();

    ComposeChunkReport rep;
    rep.chunk_index = static_cast<int>(ci);
    rep.start = ch.start;
    rep.length = ch.length;
    rep.overlap_with_prev = ch.overlap_with_prev;
    rep.work_height = work_h;
    rep.work_width = work_w;
    rep.output_path = req.output_prefix + "_" + std::to_string(ci) + ".bin";

    // Check if the entire chunk has zero foreground -> 0 ms lossless BG pass-through!
    bool any_fg = false;
    for (int lf_i = 0; lf_i < ch.length; ++lf_i) {
      if (clip_stats[static_cast<size_t>(ch.start + lf_i)].has_fg) {
        any_fg = true;
        break;
      }
    }
    if (!any_fg) {
      LtxcStreamRgbWriter sw(rep.output_path, ch.length, orig_h, orig_w);
      for (int lf_i = 0; lf_i < ch.length; ++lf_i) {
        if (is_cancelled && is_cancelled()) throw std::runtime_error("cancelled");
        reader.readFrameBgOnly(ch.start + lf_i, bg_only_buf);
        sw.writeFrame(bg_only_buf.data());
      }
      sw.commit();
      rep.skipped_empty_fg = true;
      rep.total_sec = elapsedSec(t_chunk0);
      rep.peak_vram_gb = currentVramGb();
      reports.push_back(rep);
      safeEmit(emit, "chunk_done", std::to_string(ci) + " " + rep.output_path);
      continue;
    }

    // Fast-path physics-only bypass (harmonize_strength <= 0.02): streams 1 frame at a time at native res!
    if (physics_only) {
      const auto t_s1 = std::chrono::steady_clock::now();
      LtxcStreamRgbWriter sw(rep.output_path, ch.length, orig_h, orig_w);
      for (int lf_i = 0; lf_i < ch.length; ++lf_i) {
        if (is_cancelled && is_cancelled()) throw std::runtime_error("cancelled");
        reader.readFrame(ch.start + lf_i, frame_buf);
        std::vector<float> pre = applyStage1FramePhysics(
            frame_buf.bg_rgb.data(), frame_buf.fg_rgb.data(), frame_buf.alpha.data(),
            orig_h, orig_w, clip_stats[static_cast<size_t>(ch.start + lf_i)], req.params);
        sw.writeFrame(pre.data());
      }
      sw.commit();
      rep.stage1_sec = elapsedSec(t_s1);
      rep.physics_only_fastpath = true;
      rep.total_sec = elapsedSec(t_chunk0);
      rep.peak_vram_gb = currentVramGb();
      reports.push_back(rep);
      safeEmit(emit, "chunk_done", std::to_string(ci) + " " + rep.output_path);
      continue;
    }

    // Full Hybrid Stage 1 + Stage 2:
    // Stream 1 frame at a time from LTXC, run Stage 1 at work resolution, assemble comp_pre [t_pad, work_h, work_w, 3],
    // AND accumulate bin_mask_5d [1, 1, lf, lh, lw] per causal latent group on the fly (< 2.5 GB peak even at 8K!).
    const auto t_s1 = std::chrono::steady_clock::now();
    const int t_pad = computeTemporalPad(ch.length);
    const int lf = 1 + (t_pad - 1) / 8;
    const size_t work_frame_elems = static_cast<size_t>(work_h) * static_cast<size_t>(work_w) * 3ULL;
    std::vector<float> comp_pre_tpad(static_cast<size_t>(t_pad) * work_frame_elems, 0.0f);
    std::vector<mx::array> lat_groups(static_cast<size_t>(lf), mx::zeros({1, 1, 1, lh, lw}, mx::float32));

    for (int f_idx = 0; f_idx < ch.length; ++f_idx) {
      if (is_cancelled && is_cancelled()) throw std::runtime_error("cancelled");
      const int g_idx = ch.start + f_idx;
      reader.readFrame(g_idx, frame_buf);

      // Resize BG/FG/Alpha to work res BEFORE Stage 1 when work != orig (saves 4x RAM/CPU at 4K->1080p!)
      const float* bg_ptr = frame_buf.bg_rgb.data();
      const float* fg_ptr = frame_buf.fg_rgb.data();
      const float* al_ptr = frame_buf.alpha.data();
      std::vector<float> bg_w, fg_w, al_w;
      if (work_h != orig_h || work_w != orig_w) {
        bg_w = resizeSingleFrameBilinear(bg_ptr, orig_h, orig_w, 3, work_h, work_w);
        fg_w = resizeSingleFrameBilinear(fg_ptr, orig_h, orig_w, 3, work_h, work_w);
        al_w = resizeSingleFrameBilinear(al_ptr, orig_h, orig_w, 1, work_h, work_w);
        bg_ptr = bg_w.data();
        fg_ptr = fg_w.data();
        al_ptr = al_w.data();
      }

      std::vector<float> pre = applyStage1FramePhysics(
          bg_ptr, fg_ptr, al_ptr, work_h, work_w, clip_stats[static_cast<size_t>(g_idx)], req.params);
      std::memcpy(comp_pre_tpad.data() + static_cast<size_t>(f_idx) * work_frame_elems,
                  pre.data(), work_frame_elems * sizeof(float));

      mx::array m_lat = buildSingleFrameBinaryLatentMask(al_ptr, work_h, work_w, sp, r_x, r_up, r_down);
      const int li = (f_idx == 0) ? 0 : (1 + (f_idx - 1) / 8);
      lat_groups[static_cast<size_t>(li)] = mx::maximum(lat_groups[static_cast<size_t>(li)], m_lat);
      mx::eval(lat_groups[static_cast<size_t>(li)]);
    }
    // Freeze-pad trailing frames [ch.length .. t_pad-1] for both comp_pre and latent mask!
    for (int f_idx = ch.length; f_idx < t_pad; ++f_idx) {
      std::memcpy(comp_pre_tpad.data() + static_cast<size_t>(f_idx) * work_frame_elems,
                  comp_pre_tpad.data() + static_cast<size_t>(ch.length - 1) * work_frame_elems,
                  work_frame_elems * sizeof(float));
      const int li_dst = (f_idx == 0) ? 0 : (1 + (f_idx - 1) / 8);
      const int li_src = (ch.length - 1 == 0) ? 0 : (1 + (ch.length - 2) / 8);
      lat_groups[static_cast<size_t>(li_dst)] = mx::maximum(
          lat_groups[static_cast<size_t>(li_dst)], lat_groups[static_cast<size_t>(li_src)]);
      mx::eval(lat_groups[static_cast<size_t>(li_dst)]);
    }
    mx::array bin_mask_5d = (lat_groups.size() == 1) ? lat_groups[0] : mx::concatenate(lat_groups, 2);
    mx::eval(bin_mask_5d);
    lat_groups.clear();
    rep.stage1_sec = elapsedSec(t_s1);

    // Stage 2A: Causal VAE Encode of Stage-1 Pre-Harmonized Composite
    const auto t_enc0 = std::chrono::steady_clock::now();
    mx::array vae_in = [&]() {
      mx::array rgb_arr(comp_pre_tpad.data(), {t_pad, work_h, work_w, 3}, mx::float32);
      mx::array padded = fusedRgbReflectPadMetal(rgb_arr, sp.pad_h, sp.pad_w, sp.top, sp.left, enc_dtype);
      mx::eval(padded);
      return padded;
    }();
    comp_pre_tpad.clear();
    comp_pre_tpad.shrink_to_fit();

    auto [clean_latent, enc_tiled] = vae_encoder_.encode(vae_in, req.vae_precision);
    (void)enc_tiled;
    mx::eval(clean_latent);
    vae_in = mx::array(0.0f);
    rep.encode_sec = elapsedSec(t_enc0);
    mx::clear_cache();

    // Stage 2B: Native LTX-2.5 Single-Stream Binary Masked Low-Sigma Relighting
    // want_causal_cont is EXPLICITLY FALSE; global-aligned initial noise eps_0 aligns chunk overlaps seamlessly!
    const auto t_dit0 = std::chrono::steady_clock::now();
    auto [out_latent, used_md] = dit_.denoise(
        clean_latent,
        bin_mask_5d,
        prompt_embeds_,
        sigmas,
        /*eta=*/0.0f,
        req.fps,
        req.seed,
        ch.start,
        [&](int step, int total_steps) {
          std::ostringstream os;
          os << "chunk " << (ci + 1) << "/" << req.chunks.size()
             << " step " << step << "/" << total_steps
             << " (VRAM " << fmt1(currentVramGb()) << " GB)";
          safeEmit(emit, "progress", os.str());
        },
        is_cancelled);
    rep.dit_sec = elapsedSec(t_dit0);
    rep.used_multidiff = used_md;
    rep.peak_vram_gb = std::max(rep.peak_vram_gb, currentVramGb());
    clean_latent = mx::array(0.0f);
    bin_mask_5d = mx::array(0.0f);
    mx::clear_cache();

    // Stage 2C: DiffVAE Decode + Exact Crop + Resize back to Native (orig_h, orig_w)
    const auto t_dec0 = std::chrono::steady_clock::now();
    DecodeResult dec = vae_decoder_.decodeToRgb(
        out_latent,
        sp.top, sp.left, work_h, work_w,
        req.seed + static_cast<uint64_t>(ci) * 19ULL,
        req.vae_precision,
        2);
    if (is_cancelled && is_cancelled()) {
      throw std::runtime_error("cancelled");
    }
    out_latent = mx::array(0.0f);
    mx::array rgb_trim = mx::slice(dec.rgb_fhw3, {0, 0, 0, 0}, {ch.length, work_h, work_w, 3});
    mx::array rgb_f32 = mx::contiguous(mx::astype(rgb_trim, mx::float32));
    mx::eval(rgb_f32);
    dec.rgb_fhw3 = mx::array(0.0f);
    rgb_trim = mx::array(0.0f);
    mx::clear_cache();
    rep.decode_sec = elapsedSec(t_dec0);
    rep.peak_vram_gb = std::max(rep.peak_vram_gb, currentVramGb());

    // Stream frame-by-frame to native-res FP16 output (zero duplicate full-chunk native buffer at 8K!)
    const float* dec_ptr = rgb_f32.data<float>();
    LtxcStreamRgbWriter sw(rep.output_path, ch.length, orig_h, orig_w);
    for (int f_idx = 0; f_idx < ch.length; ++f_idx) {
      const float* f_src = dec_ptr + static_cast<size_t>(f_idx) * work_frame_elems;
      if (work_h == orig_h && work_w == orig_w) {
        sw.writeFrame(f_src);
      } else {
        std::vector<float> f_nat = resizeSingleFrameBilinear(f_src, work_h, work_w, 3, orig_h, orig_w);
        sw.writeFrame(f_nat.data());
      }
    }
    sw.commit();
    rgb_f32 = mx::array(0.0f);
    dec.rgb_fhw3 = mx::array(0.0f);
    mx::clear_cache();

    rep.total_sec = elapsedSec(t_chunk0);
    reports.push_back(rep);
    {
      std::ostringstream os;
      os << "chunk " << (ci + 1) << "/" << req.chunks.size()
         << " done in " << fmt2(rep.total_sec) << "s (s1 " << fmt2(rep.stage1_sec)
         << "s, enc " << fmt2(rep.encode_sec) << "s, dit " << fmt2(rep.dit_sec)
         << "s, dec " << fmt2(rep.decode_sec) << "s, peak " << fmt1(rep.peak_vram_gb) << " GB)";
      safeEmit(emit, "info", os.str());
    }
    safeEmit(emit, "chunk_done", std::to_string(ci) + " " + rep.output_path);
  }

  if (req.unload_after) {
    unloadTransformer();
  }
  return reports;
}

}  // namespace ltxcompose
