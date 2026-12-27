"""Deterministic synthetic SDR-to-HDR worker for development, unit tests, and OFX E2E tests.

Converts SDR input to scene-linear ACEScg and applies a smooth analytical inverse-tone-map
highlight expansion (> 1.0 linear ACEScg up to ~6.0 on bright speculars), emitting the exact
same stdout line protocol as `ltxhdr_engine`.
"""

from __future__ import annotations

import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402

from ltxhdr_worker import transport  # noqa: E402

# Bradford Rec.709 -> AP1 (matching ltxhdr/color_math.h)
MAT_709_TO_AP1 = np.array(
    [
        [0.6130974024, 0.3395231462, 0.0473794514],
        [0.0701937225, 0.9163538791, 0.0134523985],
        [0.0206155929, 0.1095697729, 0.8698146342],
    ],
    dtype=np.float32,
)


def srgb_to_linear(x: np.ndarray) -> np.ndarray:
    xc = np.clip(x, 0.0, 1.0)
    return np.where(xc <= 0.04045, xc / 12.92, np.power((xc + 0.055) / 1.055, 2.4)).astype(np.float32)


def synthetic_sdr_to_acescg_hdr(rgb: np.ndarray, input_cs: str) -> np.ndarray:
    x = np.nan_to_num(rgb.astype(np.float32), nan=0.0, posinf=65504.0, neginf=0.0)
    if input_cs == "srgb_gamma":
        lin709 = srgb_to_linear(x)
        ap1 = np.maximum(lin709 @ MAT_709_TO_AP1.T, 0.0)
    elif input_cs == "rec709_gamma24":
        lin709 = np.power(np.clip(x, 0.0, 1.0), 2.4).astype(np.float32)
        ap1 = np.maximum(lin709 @ MAT_709_TO_AP1.T, 0.0)
    elif input_cs == "rec709_linear":
        ap1 = np.maximum(x @ MAT_709_TO_AP1.T, 0.0)
    else:
        ap1 = np.maximum(x, 0.0)

    # Smooth highlight expansion above 0.65 linear -> pushes 1.0 white highlights to ~5.0 linear ACEScg!
    luma = 0.2722287 * ap1[..., 0] + 0.6740818 * ap1[..., 1] + 0.0536895 * ap1[..., 2]
    excess = np.maximum(luma - 0.65, 0.0)
    gain = 1.0 + 4.0 * np.power(excess / 0.35, 1.6)
    return (ap1 * gain[..., np.newaxis]).astype(np.float32)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="in_path", required=True)
    ap.add_argument("--chunks", required=True)
    ap.add_argument("--out-prefix", required=True)
    ap.add_argument("--input-colorspace", default="srgb_gamma")
    ap.add_argument("--seconds", type=float, default=0.0)
    args = ap.parse_args()

    chunks = []
    for tok in args.chunks.split(","):
        if not tok:
            continue
        s_str, n_str = tok.split(":")
        chunks.append((int(s_str), int(n_str)))

    for i, (s, n) in enumerate(chunks):
        print(f"stage {i} encoding", flush=True)
        sdr = transport.read_hdr_frames(args.in_path, s, n)
        print(f"stage {i} denoising", flush=True)
        for step in range(1, 5):
            if args.seconds > 0.0:
                time.sleep(args.seconds / (4.0 * max(1, len(chunks))))
            print(f"step {i} {step} 4", flush=True)
        print(f"stage {i} decoding", flush=True)
        hdr = synthetic_sdr_to_acescg_hdr(sdr, args.input_colorspace)
        transport.write_hdr_frames(f"{args.out_prefix}_{i}.bin", hdr, as_fp32=False)
        print(f"chunk_done {i}", flush=True)

    print("done", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
