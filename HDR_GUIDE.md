# LTX-SDR-2-HDR for DaVinci Resolve & Fusion Studio

**Native Apple Silicon C++20 MLX 0.33.0 SDR-to-HDR OpenFX plugin.** Expands any SDR video or still image (real-world footage, broadcast Rec.709, sRGB, AI-generated video, stills `F=1`, arbitrary/odd/portrait/HD/2K/4K/6K/8K resolutions) to true scene-linear HDR at **1:1 native pixel resolution** with zero pre/post downscaling.

Strictly independent from **LTX Alpha Gen** (`LTXAlphaGen.ofx.bundle`): separate plugin ID (`com.creativevideotips.ltx.sdr2hdr`), separate bundle (`LTXSDR2HDR.ofx.bundle`), separate config (`~/.config/ltx-sdr2hdr/config.conf`), separate HDR frame cache (`~/.cache/ltx-sdr2hdr/frames`), and separate resident engine binary (`ltxhdr_engine`).

---

## Key Architecture & Performance

- **1:1 Native Resolution (No Pre/Post Scaling)**: Uses centered mirror/reflect padding to multiples of 32 (with exact safe guards for tiny/odd dimensions), automatic **MultiDiffusion spatial tiling** (`> 2.2 Mpx` or `> 2048 px`, aspect-aware tiles, `>= 50%` overlap, zero-cliff Hann interior windows), and **Stage 4+5 spatial+temporal tiled DiffVAE** with stateless global-coordinate SplitMix64 Box-Muller noise so tile overlaps share identical noise and blend seamlessly in FP32 ACEScct.
- **Exact AMPAS S-2016-001 ACEScct Color Pipeline**:
  - 6 Input Color Spaces: `Rec.709 / sRGB Display`, `Rec.709 / Gamma 2.4`, `Rec.709 / sRGB Linear`, `ACEScg`, `ACEScct`, `ACES2065-1`
  - 6 Real-Time Output Color Spaces (instant switching without re-running inference): `ACEScg (Scene-Linear HDR)`, `Rec.709 Linear (HDR)`, `ACEScct (Log HDR)`, `ACES2065-1 (AP0 Linear HDR)`, `Rec.2020 PQ (ST.2084)`, `Rec.2020 HLG (BT.2100 Lightricks rolloff)`
  - Strictly subnormal-preserving IEEE-754 FP16 transport/cache (`5.96e-8 .. 6.1e-5` preserved so 10-bit PQ low codes `0..24` are never crushed to black).
- **Custom Metal Kernels & Mixed Precision**:
  - Video-only distilled Q8 DiT (audio branch stripped) + **Unfused BF16 batched-A LoRA** (default — zero Q8 re-quantization loss on small IC-LoRA deltas, zero 14.5 GB fused disk cache, 0.6 s warm load, **15.3 GB** resident unified memory).
  - **FP32 VAE Encoder** (prevents 7-bit BF16 shadow quantization in ACEScct; automatic 256 px-overlap spatial tiling for 4K+ video keeps peak unified memory strictly `< 96 GB`).
  - **AutoMixed DiffVAE** (Stages 1–4 BF16, Stage 5 FP16 attention + true FP32 SwiGLU + FP32 output head, automatic `!isfinite` retry in `ExactFp32`): **73.05 dB ACEScct PSNR** vs `ExactFp32` at **2× faster decode** and **7.4 GB lower unified memory**.
- **Arbitrary Clip Lengths**: Overlapping temporal chunking (`Auto` / `Half 73` / `Quarter 33`, plus automatic step-down under the 96 GB budget) with perceptual ACEScct log-space overlap crossfading and causal frame-0 zero-weight.
- **Real-Time Post-Inference Controls (Instant in Viewer)**:
  - `View Mode`: `HDR Output`, `SDR Tone-Mapped Preview`, `Split Wipe (SDR | HDR)`, `Highlight Headroom Heatmap`, `False Color (ACEScg Stops)`
  - `HDR Strength` (perceptual ACEScct blend), `Highlight Boost` ($C^1$-continuous above 1.0), `Detail Preserve` (zero-halo luminance-only high-frequency transfer gated by 5-tap max-dilated Rec.709 + HDR highlight mask), `PQ Diffuse White (nits)`
- **OpenEXR Export (`Save HDR EXR Sequence`)**: Writes standard 32-byte binary OpenEXR `chromaticities` attributes, enforces strict uncompressed SMPTE ST 2065-4 ACES Container compliance for `ACES2065-1`, and adds a Fusion `Loader` node.

---

## Setup & Installation

### 1. Build & Install
```bash
./build.sh
./install.sh
```
Quit DaVinci Resolve and Fusion Studio before running `./install.sh`. Both `LTXAlphaGen.ofx.bundle` and `LTXSDR2HDR.ofx.bundle` install into `/Library/OFX/Plugins`.

### 2. Download Models (~23.4 GB, Shares Base Weights with LTX Alpha Gen)
`LTX-SDR-2-HDR` omits Gemma-4 and the text connector (~20 GB saved) because Lightricks ships precomputed scene embeddings with the IC-LoRA.

1. Accept the license on Hugging Face:
   - https://huggingface.co/Lightricks/LTX-2.5-22b-IC-LoRA-SDR-To-HDR
2. Create a Read token at https://huggingface.co/settings/tokens
3. Run the setup helper (reuses existing verified LTX-2.5 weights in `~/LTX-2.5` automatically):
```bash
HF_TOKEN=hf_... python3 src/hdr_helper/setup_hdr_mlx.py --model-dir ~/LTX-2.5
```
If your base LTX-2.5 MLX weights are in another directory (e.g. a Hugging Face cache), pass `--existing /path/to/models --link`.

---

## Measured Benchmarks (Apple M3 Ultra, MLX 0.33.0, Native 1:1 Resolution)

| Case | Resolution & Frames | Quality | VAE | Total Time | Peak Unified Memory | Notes |
|---|---|---|---|---|---|---|
| Odd still | `333×219 × 1f` | Fast (4-step) | AutoMixed | `2.72 s` | `16.34 GB` | Exact 1:1 native dims |
| Portrait video | `540×960 × 9f` | Fast (4-step) | AutoMixed | `14.97 s` | `22.79 GB` | Native vertical |
| 1080p still | `1920×1080 × 1f` | Fast (4-step) | AutoMixed | `36.10 s` | `36.20 GB` | **73.05 dB PSNR** vs ExactFp32 |
| 1080p still | `1920×1080 × 1f` | Fast (4-step) | ExactFp32 | `49.96 s` | `43.62 GB` | Reference FP32 DiffVAE |
| 1080p video | `1920×1080 × 9f` | Turbo (2-step) | AutoMixed | `44.07 s` | `38.09 GB` | Preview speed |
| 1080p video | `1920×1080 × 9f` | Fast (4-step) | AutoMixed | `66.13 s` | `38.09 GB` | Default quality |
| 1080p video (2× HQ) | `1920×1080 × 9f` | Fast (4-step) | AutoMixed | `101.85 s` | `58.10 GB` | 17 internal frames (2× hold) |
| 4K UHD video | `3840×2160 × 9f` | Turbo (2-step) | AutoMixed | `361.06 s` | `46.30 GB` | MultiDiffusion + Stage 4+5 Tiled DiffVAE, seamless (`0.000242` vs `0.000294`) |
