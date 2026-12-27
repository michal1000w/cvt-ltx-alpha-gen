"""Unit tests for LTX-SDR-2-HDR Python worker, EXR writer, ACEScct overlap blend, and cache LRU."""

from __future__ import annotations

import json
import os
import stat
import subprocess
import sys
import tempfile
import time
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402

import hdr_job  # noqa: E402
import hdr_save_output  # noqa: E402
from ltxhdr_worker import cache, exr_hdr, fusion_link, transport  # noqa: E402

HELPER_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "hdr_helper")
sys.path.insert(0, HELPER_DIR)
import setup_hdr_mlx  # noqa: E402
import urllib.request  # noqa: E402


class TestHdrWorker(unittest.TestCase):
    def test_transport_roundtrip_fp16_and_fp32(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            src = np.array(
                [[[[0.0, 0.5, 1.0], [2.5, 18.0, 1e-5]], [[np.nan, np.inf, -np.inf], [0.18, 4.25, 100.0]]]],
                dtype=np.float32,
            )
            p16 = os.path.join(td, "ltxhdr_t16.bin")
            transport.write_hdr_frames(p16, src, as_fp32=False)
            self.assertEqual(stat.S_IMODE(os.stat(p16).st_mode), 0o600)
            rd16 = transport.read_hdr_frames(p16)
            self.assertEqual(rd16.shape, src.shape)
            self.assertTrue(np.all(np.isfinite(rd16)))
            self.assertAlmostEqual(float(rd16[0, 0, 1, 1]), 18.0, places=2)
            self.assertGreater(float(rd16[0, 0, 1, 2]), 0.0)  # subnormal preserved

            p32 = os.path.join(td, "ltxhdr_t32.bin")
            transport.write_hdr_frames(p32, src, as_fp32=True)
            rd32 = transport.read_hdr_frames(p32)
            self.assertEqual(float(rd32[0, 1, 0, 0]), 0.0)       # NaN sanitized
            self.assertEqual(float(rd32[0, 1, 0, 1]), 65504.0)   # +Inf clamped
            self.assertEqual(float(rd32[0, 1, 0, 2]), -65504.0)  # -Inf clamped

    def test_exr_hdr_chromaticities_and_smpte_st2065_4(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            img = np.ones((20, 32, 3), dtype=np.float32) * np.array([0.5, 4.5, 12.25], dtype=np.float32)
            img[0, 0, 0] = np.nan
            img[0, 1, 0] = 999999.0

            # 1. ACEScg (ZIP compressed + AP1 chromaticities)
            p_cg = os.path.join(td, "acescg.exr")
            exr_hdr.write_exr_hdr(p_cg, img, colorspace="acescg")
            self.assertEqual(stat.S_IMODE(os.stat(p_cg).st_mode), 0o644)
            rgb, alpha, meta, chrom, comp = exr_hdr.read_exr_hdr(p_cg)
            self.assertIsNone(alpha)
            self.assertEqual(comp, exr_hdr.COMPRESSION_ZIP)
            self.assertIsNotNone(chrom)
            self.assertAlmostEqual(chrom[0], 0.713, places=4)
            self.assertAlmostEqual(chrom[6], 0.32168, places=5)
            self.assertTrue(np.all(np.isfinite(rgb)))
            self.assertEqual(float(rgb[0, 0, 0]), 0.0)
            self.assertAlmostEqual(float(rgb[0, 1, 0]), 65504.0, places=0)
            self.assertAlmostEqual(float(rgb[5, 5, 2]), 12.25, places=1)
            self.assertEqual(meta.get("software"), "LTX-SDR-2-HDR")

            # 2. ACES2065-1 (MUST be UNCOMPRESSED SMPTE ST 2065-4 + AP0 chromaticities + acesImageContainerFlag=1)
            p_ap0 = os.path.join(td, "aces2065_1.exr")
            exr_hdr.write_exr_hdr(p_ap0, img, colorspace="aces2065_1")
            rgb2, _a2, meta2, chrom2, comp2 = exr_hdr.read_exr_hdr(p_ap0)
            self.assertEqual(comp2, exr_hdr.COMPRESSION_NONE)
            self.assertEqual(meta2.get("acesImageContainerFlag"), "1")
            self.assertAlmostEqual(chrom2[0], 0.73470, places=4)
            self.assertAlmostEqual(chrom2[5], -0.07700, places=4)
            self.assertAlmostEqual(float(rgb2[5, 5, 1]), 4.5, places=1)

    def test_acescct_log_blend_vs_linear_bloom(self) -> None:
        # Blending 0.1 and 10.0 in perceptual ACEScct log space yields geometric-like ~1.0,
        # NOT 5.05 (which linear RGB blend would produce and bloom visibly!).
        a = np.full((4, 4, 3), 0.1, dtype=np.float32)
        b = np.full((4, 4, 3), 10.0, dtype=np.float32)
        blended = hdr_job.blend_hdr_frames_acescct(a, b, 0.5)
        self.assertGreater(float(blended[0, 0, 0]), 0.9)
        self.assertLess(float(blended[0, 0, 0]), 1.1)

    def test_cache_lru_sweep(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            img = np.ones((64, 64, 3), dtype=np.float32)
            for idx in range(5):
                k = f"{idx:02d}" + "a" * 30
                cache.write_hdr_frame(td, k, img)
                p = cache.frame_path(td, k)
                t = time.time() - (100 - idx * 10)
                os.utime(p, (t, t))
            # Cap at ~0.00006 GB = 60 KB (each 64x64x3 FP16 file is ~24.6 KB -> keeps 2 newest!)
            removed, freed = cache.sweep_cache(td, cap_gb=0.00006)
            self.assertEqual(removed, 3)
            self.assertGreater(freed, 70000)
            self.assertFalse(os.path.exists(cache.frame_path(td, "00" + "a" * 30)))
            self.assertTrue(os.path.exists(cache.frame_path(td, "04" + "a" * 30)))

    def test_hdr_job_dummy_roundtrip_with_overlap(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            staging = os.path.join(td, "staging")
            cache_root = os.path.join(td, "cache")
            os.makedirs(staging)
            os.makedirs(cache_root)
            in_bin = os.path.join(staging, "ltxhdr_input.bin")
            sdr = np.full((6, 16, 24, 3), 0.95, dtype=np.float32)
            transport.write_hdr_frames(in_bin, sdr, as_fp32=True)

            keys = [f"{i:02d}" + "b" * 30 for i in range(6)]
            # Two overlapping chunks: [0,4] and [2,4]
            manifest = {
                "job_id": "test1",
                "node_id": "node1",
                "input": in_bin,
                "width": 24,
                "height": 16,
                "frames": 6,
                "chunks": [[0, 4], [2, 4]],
                "high_quality_holds": [False, False],
                "frame_keys": keys,
                "contrib": [
                    [[0, 1.0]],
                    [[0, 1.0]],
                    [[0, 0.5], [1, 0.5]],
                    [[0, 0.2], [1, 0.8]],
                    [[1, 1.0]],
                    [[1, 1.0]],
                ],
                "cache_root": cache_root,
                "worker": os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "hdr_dummy_worker.py"),
                "input_colorspace": "srgb_gamma",
                "quality_mode": "fast",
                "vae_precision": "auto",
                "fps": 24.0,
                "seconds": 0.0,
            }
            man_path = os.path.join(staging, "ltxhdr_manifest.json")
            with open(man_path, "w", encoding="utf-8") as f:
                json.dump(manifest, f)

            job_py = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "hdr_job.py")
            r = subprocess.run([sys.executable, "-B", job_py, man_path, "--no-ui"], capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, msg=r.stdout + r.stderr)
            # Staged input and manifest cleaned up
            self.assertFalse(os.path.exists(in_bin))
            self.assertFalse(os.path.exists(man_path))
            # All 6 HDR frames cached with genuine > 1.0 HDR specular expansion!
            for k in keys:
                fp = cache.frame_path(cache_root, k)
                self.assertTrue(os.path.exists(fp))
                arr = transport.read_hdr_frames(fp)
                self.assertGreater(float(arr.max()), 2.0)

    def test_exr_srgb_linear_alias_and_lua_escape(self) -> None:
        self.assertIn("srgb_linear", exr_hdr.CHROMATICITIES)
        self.assertEqual(exr_hdr.CHROMATICITIES["srgb_linear"], exr_hdr.CHROMATICITIES["rec709_linear"])
        escaped = fusion_link.lua_string('a"b\\c\nd\re\x00f')
        self.assertNotIn("\x00", escaped)
        self.assertIn("\\r", escaped)
        self.assertIn('\\"', escaped)

    def test_setup_redirect_strips_auth_and_merges_config(self) -> None:
        handler = setup_hdr_mlx._KeepTokenOnHost()
        req = urllib.request.Request(
            "https://huggingface.co/Lightricks/model/file.safetensors",
            headers={"Authorization": "Bearer hf_secret_token"},
        )
        # Cross-host redirect to CDN MUST strip Authorization
        nxt = handler.redirect_request(req, None, 302, "Found", {}, "https://cdn-lfs.xethub.hf.co/blob")
        self.assertIsNone(nxt.get_header("Authorization"))
        # Same-host redirect keeps Authorization
        same = handler.redirect_request(req, None, 302, "Found", {}, "https://huggingface.co/other")
        self.assertEqual(same.get_header("Authorization"), "Bearer hf_secret_token")

        # Config merge preserves user-set keys like cache_root
        with tempfile.TemporaryDirectory() as td:
            cfg_p = os.path.join(td, "config.conf")
            setup_hdr_mlx.write_hdr_config({"cache_root": "/custom/cache", "cache_cap_gb": "250"}, cfg_p)
            setup_hdr_mlx.write_hdr_config({"model_dir": "/models"}, cfg_p)
            with open(cfg_p, encoding="utf-8") as f:
                txt = f.read()
            self.assertIn("cache_root=/custom/cache", txt)
            self.assertIn("model_dir=/models", txt)
            self.assertEqual(stat.S_IMODE(os.stat(cfg_p).st_mode), 0o600)

    def test_hdr_job_engine_cli_and_json_contract(self) -> None:
        # Verify hdr_job.py builds exact CLI flags & JSON schema expected by ltxhdr_engine!
        src_job = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "hdr_job.py")
        with open(src_job, encoding="utf-8") as f:
            code = f.read()
        self.assertNotIn("--lora-path", code)
        self.assertNotIn("--embeddings-path", code)
        self.assertNotIn("--no-keep-transformer", code)
        self.assertIn('"--precision"', code)
        self.assertIn('"--staging-dir"', code)
        self.assertIn('"precision":', code)
        self.assertIn('"holds": [2 if hq else 1', code)

    def test_save_output_cleans_staging_on_failure(self) -> None:
        class FakeLink:
            def locate(self, host, node_id, folder):
                return {"folder": "/tmp", "wanted": True, "comp_name": "shot", "problem": "", "fuscript": "", "size": (16, 16)}

            def render(self, host, node_id, token, first, last):
                return [], "simulated render failure"

        with tempfile.TemporaryDirectory() as td:
            st = os.path.join(td, "ltxhdr_save_abc123")
            os.makedirs(st)
            ok, msg = hdr_save_output.save("fusion", "n1", "tok", 0, 1, "Comp:", st, "acescg", link=FakeLink())
            self.assertFalse(ok)
            self.assertIn("simulated render failure", msg)
            self.assertFalse(os.path.exists(st))


if __name__ == "__main__":
    unittest.main()
