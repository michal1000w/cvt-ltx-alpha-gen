"""Deterministic zero-GPU dummy LTX-Compose worker for fast unit / OFX integration tests."""
from __future__ import annotations

import numpy as np


def run_dummy_compose(frames_hw7: np.ndarray) -> np.ndarray:
    """Alpha-over FG onto BG with a subtle warm/cool harmonization shift so tests verify pixel output."""
    f = frames_hw7.astype(np.float32)
    bg = np.clip(f[..., 0:3], 0.0, 1.0)
    fg = np.clip(f[..., 3:6], 0.0, 1.0)
    al = np.clip(f[..., 6:7], 0.0, 1.0)
    bg_mean = np.mean(bg, axis=(1, 2), keepdims=True)
    fg_harm = np.clip(fg * 0.85 + bg_mean * 0.15, 0.0, 1.0)
    out = fg_harm * al + bg * (1.0 - al)
    return np.clip(out, 0.0, 1.0).astype(np.float16)
