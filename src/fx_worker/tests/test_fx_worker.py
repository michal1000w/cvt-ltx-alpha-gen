#!/usr/bin/env python3
"""Unit tests for LTX-FX worker: prompt hygiene, two-level cache, chunking, overlap blend, security."""
from __future__ import annotations

import json
import os
import struct
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

WORKER_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(WORKER_DIR))

from fx_enhance_cli import deterministic_expand
from fx_prompt import analyze_scene_telemetry, sanitize_prompt_text
from ltxfx_worker.cache import compute_thumb_4ch, frame_cache_key, sweep_frame_cache, write_cached_fx_frame
from ltxfx_worker.oslayer import is_valid_hex_id
from ltxfx_worker.transport import (
    clamp_fx_chunk_frames,
    endpoint_exact_cosine_weight,
    plan_fx_chunks,
    read_ltxf_fp16,
)


def write_ltxf(path: Path, arr: np.ndarray) -> None:
    f, h, w, c = arr.shape
    hdr = struct.pack("<4sIIIII", b"LTXF", 1, w, h, f, c)
    path.write_bytes(hdr + np.ascontiguousarray(arr, dtype=np.float16).tobytes())


class TestFxWorker(unittest.TestCase):
    def test_sanitize_prompt_text(self) -> None:
        raw = "add\x00 glowing\nfire\r\tbehind\x07 car"
        clean = sanitize_prompt_text(raw)
        self.assertNotIn("\x00", clean)
        self.assertNotIn("\n", clean)
        self.assertEqual(clean, "add glowing fire behind car")

        huge = "a" * 5000
        self.assertLessEqual(len(sanitize_prompt_text(huge, 4096).encode("utf-8")), 4096)

    def test_deterministic_expand_strips_meta_verbs(self) -> None:
        t = {"lighting": "soft overcast daylight", "warmth": "neutral balanced", "motion": "steady locked-off camera", "mask_desc": "middle-center region (~20% of frame)"}
        out = deterministic_expand("add a glowing blue sci-fi portal", "masked_region", t)
        self.assertIn("glowing blue sci-fi portal", out)
        self.assertNotIn("add a ", out.lower())

        bg = deterministic_expand("replace background with snowy alpine peaks", "background_replace", t)
        self.assertIn("snowy alpine peaks", bg)
        self.assertNotIn("replace background", bg.lower())

    def test_scene_telemetry_and_ltxf_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "ltxfx_sample.bin"
            arr = np.zeros((5, 32, 64, 4), dtype=np.float32)
            arr[..., 0] = 0.7
            arr[..., 1] = 0.5
            arr[..., 2] = 0.3
            arr[:, 8:24, 16:48, 3] = 1.0
            write_ltxf(p, arr)

            loaded = read_ltxf_fp16(p)
            self.assertEqual(loaded.shape, (5, 32, 64, 4))
            tel = analyze_scene_telemetry(p, "masked_region", False)
            self.assertIn("warm", tel["warmth"])
            self.assertIn("middle-center", tel["mask_desc"])

    def test_chunk_plan_and_endpoint_weights(self) -> None:
        self.assertEqual(clamp_fx_chunk_frames(73, 4320, 7680), 17)
        self.assertEqual(clamp_fx_chunk_frames(0, 2160, 3840), 33)
        self.assertEqual(clamp_fx_chunk_frames(0, 1080, 1920), 73)

        chunks = plan_fx_chunks(41, 17, 9)
        self.assertEqual(len(chunks), 4)
        self.assertEqual(chunks[0], {"start": 0, "length": 17, "overlap": 0})
        self.assertEqual(chunks[1], {"start": 8, "length": 17, "overlap": 9})
        self.assertEqual(chunks[2], {"start": 16, "length": 17, "overlap": 9})
        self.assertEqual(chunks[3], {"start": 24, "length": 17, "overlap": 9})

        self.assertAlmostEqual(endpoint_exact_cosine_weight(0, 9), 0.0, places=6)
        self.assertAlmostEqual(endpoint_exact_cosine_weight(4, 9), 0.5, places=6)
        self.assertAlmostEqual(endpoint_exact_cosine_weight(8, 9), 1.0, places=6)

    def test_cache_and_sweep_excludes_prompt_cache(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            pc = root / "prompt-cache"
            pc.mkdir()
            emb = pc / "emb_0123456789abcdef0123456789abcdef.safetensors"
            emb.write_bytes(b"X" * 4096)

            key = frame_cache_key("0123456789abcdef", 0, "sig123", 0)
            self.assertTrue(is_valid_hex_id(key))
            self.assertFalse(is_valid_hex_id("../evil"))
            rgb = np.full((16, 16, 3), 0.5, dtype=np.float16)
            thumb = compute_thumb_4ch(rgb, np.ones((16, 16), dtype=np.float16))
            write_cached_fx_frame(root, key, rgb, thumb)

            # Force sweep with tiny limit: prompt-cache must NEVER be touched!
            sweep_frame_cache(root, 0.000001)
            self.assertTrue(emb.exists())


if __name__ == "__main__":
    unittest.main()
