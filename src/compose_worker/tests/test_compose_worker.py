#!/usr/bin/env python3
"""Unit tests for LTX-Compose worker: telemetry, prompt hygiene, 7-ch LTXC streaming, chunking, cache."""
from __future__ import annotations

import struct
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

WORKER_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(WORKER_DIR))

from compose_enhance_cli import deterministic_compose_prompt
from compose_prompt import analyze_compose_telemetry, sanitize_prompt_text
from ltxcompose_worker.cache import (
    compute_thumb_7ch,
    frame_cache_key,
    sweep_frame_cache,
    write_cached_compose_frame,
)
from ltxcompose_worker.oslayer import is_valid_hex_id
from ltxcompose_worker.transport import (
    clamp_compose_chunk_frames,
    endpoint_exact_cosine_weight,
    plan_compose_chunks,
    read_ltxc_fp16,
    read_ltxc_frame_fp16,
)


def write_ltxc(path: Path, arr: np.ndarray) -> None:
    f, h, w, c = arr.shape
    hdr = struct.pack("<4sIIIII", b"LTXC", 1, w, h, f, c)
    path.write_bytes(hdr + np.ascontiguousarray(arr, dtype=np.float16).tobytes())


class TestComposeWorker(unittest.TestCase):
    def test_prompt_hygiene_and_deterministic_zero_prompt(self) -> None:
        raw = "warm\x00 rim\nlight\r\tfrom left"
        self.assertEqual(sanitize_prompt_text(raw), "warm rim light from left")
        tel = {"lighting": "low-key night", "warmth": "cool blue-cyan", "key_dir": "directional key light from the right", "contrast": "dramatic contrast"}
        p0 = deterministic_compose_prompt("", tel)
        self.assertIn("single cohesive live-action film shot", p0.lower())
        self.assertIn("cool blue-cyan", p0)
        p1 = deterministic_compose_prompt("neon pink edge glow", tel)
        self.assertIn("neon pink edge glow", p1)

    def test_ltxc_7ch_streaming_and_telemetry(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "ltxc_sample.bin"
            arr = np.zeros((5, 32, 64, 7), dtype=np.float32)
            # Warm sunlit BG brighter on right
            arr[:, :, :32, 0] = 0.55
            arr[:, :, :32, 1] = 0.45
            arr[:, :, :32, 2] = 0.30
            arr[:, :, 32:, 0] = 0.85
            arr[:, :, 32:, 1] = 0.72
            arr[:, :, 32:, 2] = 0.50
            arr[:, 8:24, 16:48, 3:6] = 0.6
            arr[:, 8:24, 16:48, 6] = 1.0
            write_ltxc(p, arr)

            full = read_ltxc_fp16(p)
            self.assertEqual(full.shape, (5, 32, 64, 7))
            f2 = read_ltxc_frame_fp16(p, 2)
            self.assertEqual(f2.shape, (32, 64, 7))
            np.testing.assert_array_equal(f2, full[2])

            tel = analyze_compose_telemetry(p)
            self.assertIn("warm", tel["warmth"])
            self.assertIn("right", tel["key_dir"])

    def test_chunk_plan_and_cache_sweep_safety(self) -> None:
        self.assertEqual(clamp_compose_chunk_frames(73, 4320, 7680), 17)
        self.assertEqual(clamp_compose_chunk_frames(0, 2160, 3840), 33)
        chunks = plan_compose_chunks(25, 17, 9)
        self.assertEqual(len(chunks), 2)
        self.assertAlmostEqual(endpoint_exact_cosine_weight(0, 9), 0.0, places=6)
        self.assertAlmostEqual(endpoint_exact_cosine_weight(8, 9), 1.0, places=6)

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            pc = root / "prompt-cache"
            pc.mkdir()
            emb = pc / "emb_0123456789abcdef0123456789abcdef.safetensors"
            emb.write_bytes(b"Z" * 4096)
            user_dir = root / "MyProject"
            user_dir.mkdir()
            user_file = user_dir / "important.cmf"
            user_file.write_bytes(b"KEEP" * 1024)

            key = frame_cache_key("0123456789abcdef", 0, "sig_cmp", 0)
            self.assertTrue(is_valid_hex_id(key))
            rgb = np.full((16, 16, 3), 0.5, dtype=np.float16)
            src7 = np.full((16, 16, 7), 0.5, dtype=np.float16)
            thumb = compute_thumb_7ch(src7)
            self.assertEqual(thumb.shape, (36, 64, 7))
            write_cached_compose_frame(root, key, rgb, thumb)

            sweep_frame_cache(root, 0.000001)
            self.assertTrue(emb.exists())
            self.assertTrue(user_file.exists())


if __name__ == "__main__":
    unittest.main()
