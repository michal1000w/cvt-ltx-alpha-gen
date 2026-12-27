"""Unit & integration tests for src/vfx_worker/ and src/vfx_helper/setup_vfx_mlx.py."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
import urllib.request

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
WORKER_DIR = os.path.dirname(HERE)
HELPER_DIR = os.path.join(os.path.dirname(WORKER_DIR), "vfx_helper")
sys.path.insert(0, WORKER_DIR)
sys.path.insert(0, HELPER_DIR)

import setup_vfx_mlx  # noqa: E402
import vfx_job  # noqa: E402
from ltxvfx_worker import cache, transport  # noqa: E402


class TestVfxWorker(unittest.TestCase):
    def test_transport_3ch_and_4ch_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            p3 = os.path.join(d, "ltxvfx_3ch.bin")
            arr3 = np.linspace(0.0, 1.0, 2 * 6 * 8 * 3, dtype=np.float32).reshape(2, 6, 8, 3)
            transport.write_vfx_frames(p3, arr3, as_fp32=False)
            out3 = transport.read_vfx_frames(p3, 0, 2)
            self.assertEqual(out3.shape, (2, 6, 8, 3))
            self.assertLess(np.max(np.abs(out3 - arr3)), 1e-3)

            p4 = os.path.join(d, "ltxvfx_4ch.bin")
            arr4 = np.linspace(0.0, 1.0, 2 * 6 * 8 * 4, dtype=np.float32).reshape(2, 6, 8, 4)
            transport.write_vfx_frames(p4, arr4, as_fp32=False)
            out4 = transport.read_vfx_frames(p4, 0, 2)
            self.assertEqual(out4.shape, (2, 6, 8, 4))
            self.assertLess(np.max(np.abs(out4 - arr4)), 1e-3)

    def test_vfx_job_end_to_end_all_6_tasks_and_causal_overlap(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            root = os.path.join(d, "cache")
            os.makedirs(root, exist_ok=True)
            for task in vfx_job.VALID_TASKS:
                is_cp = (task == "cleanplate")
                ch = 4 if is_cp else 3
                inp = os.path.join(d, f"ltxvfx_in_{task}.bin")
                frames = np.full((6, 16, 20, ch), 0.35, dtype=np.float32)
                if is_cp:
                    frames[..., 3] = 0.0
                    frames[:, 4:12, 6:14, :3] = np.array([0.95, 0.05, 0.05], dtype=np.float32)
                    frames[:, 4:12, 6:14, 3] = 1.0
                transport.write_vfx_frames(inp, frames, as_fp32=False)

                keys = [f"{task[:4]}{i:012d}" for i in range(6)]
                # 2 overlapping chunks: [0..4) and [2..6), testing causal frame-0 guard at f=2!
                chunks = [[0, 4], [2, 4]]
                contrib = [
                    [[0, 1.0]],
                    [[0, 1.0]],
                    [[0, 0.5], [1, 0.5]],  # chunk 1's frame 0 -> forced wb=0.0!
                    [[0, 0.25], [1, 0.75]],
                    [[1, 1.0]],
                    [[1, 1.0]],
                ]
                manifest = os.path.join(d, f"ltxvfx_man_{task}.json")
                with open(manifest, "w", encoding="utf-8") as f:
                    json.dump(
                        {
                            "job_id": f"job_{task}",
                            "task": task,
                            "title": f"LTX-{task}",
                            "cache_root": root,
                            "input": inp,
                            "worker": os.path.join(WORKER_DIR, "vfx_dummy_worker.py"),
                            "width": 20,
                            "height": 16,
                            "frames": 6,
                            "frame_keys": keys,
                            "chunks": chunks,
                            "holds": [1, 1],
                            "contrib": contrib,
                            "clean_plate_use_mask": is_cp,
                            "cache_cap_gb": 100.0,
                        },
                        f,
                    )
                r = subprocess.run([sys.executable, os.path.join(WORKER_DIR, "vfx_job.py"), manifest, "--no-ui"], check=False)
                self.assertEqual(r.returncode, 0, f"vfx_job failed for task={task}")
                self.assertFalse(os.path.exists(inp), "staged input cleaned up")
                for k in keys:
                    fp = cache.frame_path(root, k)
                    self.assertTrue(os.path.isfile(fp), f"cached frame missing for {task}/{k}")
                if is_cp:
                    f0 = transport.read_vfx_frames(cache.frame_path(root, keys[0]), 0, 1)[0]
                    # Center of masked red object should be replaced with background ~0.35!
                    self.assertLess(abs(float(f0[8, 10, 0]) - 0.35), 0.05)

    def test_engine_request_contract(self) -> None:
        m = {
            "job_id": "abc",
            "task": "cleanplate",
            "precision": "mlx-q8",
            "input": "/tmp/ltxvfx_in.bin",
            "chunks": [[0, 9]],
            "quality_mode": "fast",
            "working_scale": "adaptive_1080",
            "vae_precision": "auto",
            "lora_mode": "unfused",
            "lora_strength": 0.9,
            "force_grayscale": False,
            "clean_plate_use_mask": True,
            "clean_plate_mask_expand": 20,
            "fps": 24.0,
            "seed": 7,
            "model_dir": "/tmp/models",
            "unload": True,
        }
        req = vfx_job.build_engine_request(m, "/tmp/ltxvfx_out", "/tmp", [1])
        self.assertEqual(req["task"], "cleanplate")
        self.assertEqual(req["precision"], "mlx-q8")
        self.assertEqual(req["holds"], [1])
        self.assertTrue(req["clean_plate_use_mask"])
        self.assertEqual(req["clean_plate_mask_expand"], 20)

    def test_cache_lru_sweep_and_paired_thumb_removal(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            sub = os.path.join(d, "ab")
            os.makedirs(sub)
            f1 = os.path.join(sub, "ab0001.vfxf")
            t1 = os.path.join(sub, "ab0001.thumb")
            f2 = os.path.join(sub, "ab0002.vfxf")
            with open(f1, "wb") as f:
                f.write(b"x" * 10000)
            with open(t1, "wb") as f:
                f.write(b"t" * 100)
            with open(f2, "wb") as f:
                f.write(b"y" * 10000)
            os.utime(f1, (1000, 1000))
            os.utime(f2, (2000, 2000))
            removed, freed = cache.sweep_cache(d, cap_gb=0.000012)  # 12 KB cap -> evicts oldest f1 + t1
            self.assertEqual(removed, 1)
            self.assertGreaterEqual(freed, 10000)
            self.assertFalse(os.path.exists(f1))
            self.assertFalse(os.path.exists(t1))
            self.assertTrue(os.path.exists(f2))

    def test_setup_redirect_auth_stripping_and_config_merge(self) -> None:
        h = setup_vfx_mlx._KeepTokenOnHost()
        req = urllib.request.Request("https://huggingface.co/file", headers={"Authorization": "Bearer secret"})
        # Cross-host redirect strips Authorization
        nxt_cross = h.redirect_request(req, None, 302, "Found", {}, "https://cdn.s3.amazonaws.com/file")
        self.assertFalse(nxt_cross.has_header("Authorization"))
        # Scheme downgrade (https -> http on same host) is strictly rejected!
        with self.assertRaises(urllib.error.URLError):
            h.redirect_request(req, None, 302, "Found", {}, "http://huggingface.co/file")
        # Cross-port https strips Authorization
        nxt_port = h.redirect_request(req, None, 302, "Found", {}, "https://huggingface.co:8443/file")
        self.assertFalse(nxt_port.has_header("Authorization"))
        # Same-host https keeps Authorization
        nxt_same = h.redirect_request(req, None, 302, "Found", {}, "https://huggingface.co/other")
        self.assertTrue(nxt_same.has_header("Authorization"))

        with tempfile.TemporaryDirectory() as d:
            cfg = os.path.join(d, "config.conf")
            setup_vfx_mlx.write_vfx_config({"cache_cap_gb": "100", "model_dir": "/a"}, cfg)
            setup_vfx_mlx.write_vfx_config({"model_dir": "/b", "models_ready": "2026-12-27"}, cfg)
            with open(cfg, encoding="utf-8") as f:
                content = f.read()
            self.assertIn("cache_cap_gb=100", content)
            self.assertIn("model_dir=/b", content)
            self.assertEqual(os.stat(cfg).st_mode & 0o777, 0o600)


if __name__ == "__main__":
    unittest.main()
