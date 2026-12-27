"""Deterministic fast dummy FX worker for dev/unit testing (zero MLX dependency)."""
from __future__ import annotations

import numpy as np


def run_dummy_fx(src_f16: np.ndarray, fx_mode: str, invert_guide: bool) -> np.ndarray:
    """Apply a clean visible stylized tint inside the active generation region for dev tests."""
    rgb = src_f16[..., :3].astype(np.float32)
    # Stylized cyan/magenta FX transform for easy visual verification in dummy mode
    fx = np.empty_like(rgb)
    fx[..., 0] = np.clip(rgb[..., 0] * 0.75 + 0.20, 0.0, 1.0)
    fx[..., 1] = np.clip(rgb[..., 1] * 0.90 + 0.05, 0.0, 1.0)
    fx[..., 2] = np.clip(rgb[..., 2] * 1.15 + 0.15, 0.0, 1.0)

    if fx_mode in ("masked_region", "background_replace") and src_f16.shape[3] == 4:
        m = np.clip(src_f16[..., 3].astype(np.float32), 0.0, 1.0)
        eff_inv = (fx_mode == "background_replace") ^ bool(invert_guide)
        if eff_inv:
            m = 1.0 - m
        m3 = m[..., None]
        out = rgb * (1.0 - m3) + fx * m3
    else:
        out = fx
    return np.clip(out, 0.0, 1.0).astype(np.float16)
