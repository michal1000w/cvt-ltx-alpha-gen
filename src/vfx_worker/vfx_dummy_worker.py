"""Deterministic synthetic VFX worker for dev/test and OpenFX host E2E testing across all 6 nodes!

Supports all 6 tasks with distinct, verifiable visual transforms:
  - restore:       clean denoise + gentle contrast restore
  - decompression: smooths block noise
  - deblur:        unsharp detail boost
  - refinedetails: micro-contrast refinement
  - colorization:  adds deterministic warm-teal chroma while preserving luminance
  - cleanplate:    when ch==4 and --clean-plate-use-mask, replaces masked pixels (ch3 > 0.5)
                   with the mean color of unmasked surround pixels!
"""

from __future__ import annotations

import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402

from ltxvfx_worker import transport  # noqa: E402


def process_chunk_dummy(frames: np.ndarray, task: str, use_mask: bool) -> np.ndarray:
    rgb = np.clip(frames[..., :3].astype(np.float32), 0.0, 1.0)
    if task == "cleanplate":
        out = rgb.copy()
        if use_mask and frames.shape[3] == 4:
            mask = np.clip(frames[..., 3], 0.0, 1.0)
            for f in range(out.shape[0]):
                unmasked = mask[f] < 0.25
                if np.any(unmasked):
                    bg_mean = out[f][unmasked].mean(axis=0)
                else:
                    bg_mean = np.array([0.5, 0.5, 0.5], dtype=np.float32)
                m3 = mask[f, ..., np.newaxis]
                out[f] = out[f] * (1.0 - m3) + bg_mean * m3
        else:
            out = np.clip(out * 0.96 + 0.02, 0.0, 1.0)
        return out
    if task == "colorization":
        luma = 0.2126 * rgb[..., 0:1] + 0.7152 * rgb[..., 1:2] + 0.0722 * rgb[..., 2:3]
        out = np.concatenate(
            [np.clip(luma * 1.15, 0.0, 1.0), np.clip(luma * 0.98, 0.0, 1.0), np.clip(luma * 0.82, 0.0, 1.0)],
            axis=-1,
        )
        return out.astype(np.float32)
    if task == "deblur":
        return np.clip(rgb * 1.08 - 0.03, 0.0, 1.0).astype(np.float32)
    if task == "refinedetails":
        return np.clip(rgb * 1.05 - 0.01, 0.0, 1.0).astype(np.float32)
    if task == "decompression":
        return np.clip(rgb * 0.98 + 0.01, 0.0, 1.0).astype(np.float32)
    # restore
    return np.clip(rgb * 1.02 + 0.01, 0.0, 1.0).astype(np.float32)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--chunks", required=True)
    ap.add_argument("--out-prefix", required=True)
    ap.add_argument("--seconds", type=float, default=0.0)
    ap.add_argument("--clean-plate-use-mask", action="store_true")
    a = ap.parse_args()

    chunks = [tuple(int(x) for x in item.split(":")) for item in a.chunks.split(",") if item]
    print(f"info dummy vfx worker task={a.task} chunks={chunks}", flush=True)

    for idx, (start, length) in enumerate(chunks):
        print(f"stage {idx} preparing", flush=True)
        arr = transport.read_vfx_frames(a.inp, start, length)
        print(f"stage {idx} denoising", flush=True)
        for step in (1, 2):
            if a.seconds > 0:
                time.sleep(a.seconds / max(1, 2 * len(chunks)))
            print(f"step {idx} {step} 2", flush=True)
        print(f"stage {idx} decoding", flush=True)
        out = process_chunk_dummy(arr, a.task, a.clean_plate_use_mask)
        transport.write_vfx_frames(f"{a.out_prefix}_{idx}.bin", out, as_fp32=False)
        print(f"chunk_done {idx}", flush=True)

    print("done", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
