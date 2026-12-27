# LTX-2.5 VFX Suite for DaVinci Resolve & Fusion Studio (Apple Silicon)

Six independent, native Apple Silicon (C++20 MLX 0.33.0 + Custom Metal) OpenFX nodes packaged in `LTXVFXSuite.ofx.bundle` (isolated from `LTXAlphaGen.ofx.bundle` and `LTXSDR2HDR.ofx.bundle`):

| Resolve / Fusion Node | Plugin ID | Official Lightricks IC-LoRA |
|---|---|---|
| **LTX-Restore** | `com.creativevideotips.ltx.restore` | `Lightricks/LTX-2.5-22b-IC-LoRA-Restore` |
| **LTX-Decompression** | `com.creativevideotips.ltx.decompression` | `Lightricks/LTX-2.5-22b-IC-LoRA-Decompression` |
| **LTX-Deblur** | `com.creativevideotips.ltx.deblur` | `Lightricks/LTX-2.5-22b-IC-LoRA-Deblur` |
| **LTX-Refine-Details** | `com.creativevideotips.ltx.refinedetails` | `Lightricks/LTX-2.5-22b-IC-LoRA-Refine-Details` |
| **LTX-Colorization** | `com.creativevideotips.ltx.colorization` | `Lightricks/LTX-2.5-22b-IC-LoRA-Colorization` |
| **LTX-Clean-Plate** | `com.creativevideotips.ltx.cleanplate` | `Lightricks/LTX-2.5-22b-IC-LoRA-Clean-Plate` |

## Key Features

- **Promptless `LTX-Clean-Plate` with Rough Hint Alpha Mask**:
  - Connect a rough Polygon/B-Spline/MagicMask to the optional **`RemoveMask`** input (or pass an alpha matte on `Source` with `Mask Source = Auto / Source Alpha`).
  - No text prompt required! Uses a temporal-batched GPU pull-push mipmap surround-scene fill (`< 2 GB`), causal temporal + 32×32 spatial MAX-pool latent masking, an 80 KB broadcast `(1, 1, 1, N)` SDPA `conditioning_attention_mask`, and same-noise Rectified-Flow RePaint (`sigma_next > 0.35`).
  - Real-time feathered OFX composite (`Mask Expand`, `Mask Feather`, `Mask Overlay`) keeps **100% of unmasked background pixels bit-exact original footage**.
  - Standard opaque RGBA clips (`Alpha == 1.0` everywhere) safely fall back to **Full Frame Automatic** in `Auto` mode.
- **HDR-Safe OKLab `LTX-Colorization`**:
  - Preserves native-resolution luminance in perceptual OKLab (`std::cbrt`, smooth chroma rolloff near `L=0` and superwhite `L >= 1.0`, chroma-preserving gamut scaling) with real-time `Preserve Original Luma` and `Color Saturation` sliders.
  - Pair with `Working Scale = Fast Adaptive 1080p` or `Preview 720p` for ultra-fast 4K colorization while keeping 100% razor-sharp native 4K luminance!
- **Arbitrary Clip Lengths & Strict `< 96 GB` Peak Unified Memory**:
  - Automatic overlapping temporal chunking (`Auto` / `Half 73` / `Quarter 33`, stepping down automatically under the 96 GB memory budget) handles 1-frame stills through 10,000+ frame timelines.
  - MultiDiffusion spatial tiling (`> 2.2 Mpx` / `> 2048 px`), BF16 VAE encoder (`vol <= 80M` untiled cap + tiled fallback), pre-cached dual-dtype Stage-5 DiffVAE, and 64-bit custom Metal `fusedAddBatchedLoraMetal` with sub-second in-place LoRA hot-swapping across all 6 nodes.

## Setup & Installation

```bash
# 1. Build all three bundles (LTXAlphaGen, LTXSDR2HDR, LTXVFXSuite)
./build.sh

# 2. Download all 6 (or specific) official Lightricks IC-LoRAs (reuses shared base weights!)
python3 src/vfx_helper/setup_vfx_mlx.py --model-dir ~/LTX-2.5 --tasks all

# 3. Install into /Library/OFX/Plugins/ (quit Resolve/Fusion first)
./install.sh
```
