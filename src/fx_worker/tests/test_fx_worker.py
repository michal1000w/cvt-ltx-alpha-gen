#!/usr/bin/env python3
"""Unit tests for LTX-FX worker: prompt hygiene, two-level cache, chunking, overlap blend, security."""
from __future__ import annotations

import json
import os
import struct
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

import numpy as np

WORKER_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(WORKER_DIR))

from fx_enhance_cli import detect_edit_intent, deterministic_expand
import fx_job
from fx_prompt import (
    FX_SOURCE_FILENAME,
    FX_UNCOND_FILENAME,
    _sweep_prompt_cache_locked,
    analyze_scene_telemetry,
    ensure_fx_source_embedding,
    ensure_fx_uncond_embedding,
    sanitize_prompt_text,
)
from ltxfx_worker.cache import compute_thumb_4ch, frame_cache_key, sweep_frame_cache, write_cached_fx_frame
from ltxfx_worker.oslayer import is_valid_hex_id
from ltxfx_worker.transport import (
    clamp_fx_chunk_frames,
    fx_chunk_overlap,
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

        # Anti-hallucination & VFX-first check for localized fire/smoke prompt
        tower = deterministic_expand("tower with lots of flames, fire and very dense smoke coming from it", "masked_region", t)
        self.assertIn("flames, fire and very dense smoke", tower)
        self.assertNotIn("steel", tower.lower())
        self.assertNotIn("overcast", tower.lower())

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

        for length in (17, 33, 73, 121):
            self.assertEqual(fx_chunk_overlap(length, False), 9)
            ov = fx_chunk_overlap(length, True)
            self.assertEqual((ov % 8, (length - ov) % 8), (1, 0))  # whole latent groups on both sides
            for total in range(1, 300):
                plan = plan_fx_chunks(total, length, overlap=ov)
                self.assertEqual(plan[-1]["start"] + plan[-1]["length"], total)
                self.assertTrue(all(c["length"] > c["overlap"] for c in plan))
                self.assertTrue(all(a["length"] >= a["overlap"] + b["overlap"] - (a["start"] + a["length"] - b["start"]) for a, b in zip(plan, plan[1:])))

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

    def test_source_embedding_is_cached_and_kept(self) -> None:
        from fx_prompt import FX_SOURCE_PROMPT
        self.assertEqual(FX_SOURCE_FILENAME, "emb_fx_source_v2.safetensors")
        self.assertNotIn("plain natural light", FX_SOURCE_PROMPT.lower())
        self.assertNotIn("clear still air", FX_SOURCE_PROMPT.lower())
        with tempfile.TemporaryDirectory() as td:
            pc = Path(td) / "prompt-cache"
            pc.mkdir()
            src = pc / FX_SOURCE_FILENAME
            src.write_bytes(b"S" * 4096)
            os.utime(src, (1_000_000_000, 1_000_000_000))
            _sweep_prompt_cache_locked(pc, max_bytes=1024)
            args = dict(model_dir=Path(td) / "no_model", prompt_cache_dir=pc, worker_dir=WORKER_DIR,
                        sock_path=Path(td) / "none.sock", is_cancelled=lambda: False)
            self.assertEqual(ensure_fx_source_embedding(**args), src)

    def test_engine_build_id_follows_the_binary(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            exe = Path(td) / "engine"
            exe.write_bytes(b"a" * 10)
            first = fx_job.engine_build_id(exe)
            self.assertEqual(first, fx_job.engine_build_id(exe))
            exe.write_bytes(b"b" * 11)
            self.assertNotEqual(first, fx_job.engine_build_id(exe))

    def test_busy_daemon_is_waited_for_and_cancellable(self) -> None:
        class Progress:
            stop = False

            def cancelled(self):
                return self.stop

            def log(self, _m):
                pass

            def update(self, **_k):
                pass

        with tempfile.TemporaryDirectory() as td:
            sock = Path(td) / "e.sock"
            self.assertFalse(fx_job._wait_for_daemon(sock, Progress()))  # no daemon at all
            # Another process holds the daemon lock for a moment and never answers a ping.
            code = ("import fcntl,sys,time;f=open(sys.argv[1],'w');fcntl.lockf(f,fcntl.LOCK_EX);"
                    "print('held',flush=True);time.sleep(1.2)")
            child = subprocess.Popen([sys.executable, "-c", code, str(sock) + ".lock"], stdout=subprocess.PIPE)
            try:
                child.stdout.readline()
                self.assertTrue(fx_job._daemon_lock_held(sock))
                cancelled = Progress()
                cancelled.stop = True
                with self.assertRaises(RuntimeError):
                    fx_job._wait_for_daemon(sock, cancelled)
                t0 = time.monotonic()
                self.assertFalse(fx_job._wait_for_daemon(sock, Progress()))
                self.assertGreater(time.monotonic() - t0, 0.5)
            finally:
                child.wait()
                child.stdout.close()

    def test_prompt_cache_uncond_protection_and_symlink_safety(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            pc = Path(td) / "prompt-cache"
            pc.mkdir()
            uncond = pc / FX_UNCOND_FILENAME
            uncond.write_bytes(b"U" * 4096)
            stale = pc / "emb_0123456789abcdef0123456789abcdef.safetensors"
            stale.write_bytes(b"S" * 4096)
            # Backdate both past grace window so LRU sweep runs
            old_ts = 1_000_000_000
            os.utime(uncond, (old_ts, old_ts))
            os.utime(stale, (old_ts, old_ts))

            _sweep_prompt_cache_locked(pc, max_bytes=1024)
            # Universal APG uncond baseline MUST be protected, while stale prompt embedding is evicted
            self.assertTrue(uncond.exists())
            self.assertFalse(stale.exists())

            # Fast-path reuse of valid regular uncond file (zero subprocess needed!)
            got = ensure_fx_uncond_embedding(
                model_dir=Path(td) / "no_model",
                prompt_cache_dir=pc,
                worker_dir=WORKER_DIR,
                sock_path=Path(td) / "none.sock",
                is_cancelled=lambda: False,
            )
            self.assertEqual(got, uncond)

            # Symlinked uncond path MUST be rejected!
            pc2 = Path(td) / "pc_symlink"
            pc2.mkdir()
            ext = Path(td) / "outside.safetensors"
            ext.write_bytes(b"E" * 4096)
            os.symlink(ext, pc2 / FX_UNCOND_FILENAME)
            fake_model = Path(td) / "model"
            fake_py = fake_model / "runtime" / "ltx2-mlx" / ".venv" / "bin" / "python"
            fake_py.parent.mkdir(parents=True)
            fake_py.write_text("#!/bin/sh\n", encoding="utf-8")
            with self.assertRaises(RuntimeError):
                ensure_fx_uncond_embedding(
                    model_dir=fake_model,
                    prompt_cache_dir=pc2,
                    worker_dir=WORKER_DIR,
                    sock_path=Path(td) / "none.sock",
                    is_cancelled=lambda: False,
                )

    def test_enhance_cli_empty_enhancer_dir_fallback(self) -> None:
        import subprocess
        payload = json.dumps({
            "raw_prompt": "glowing blue portal",
            "fx_mode": "text_to_video",
            "telemetry": {},
            "enhancer_dir": "",
        })
        proc = subprocess.run(
            [sys.executable, "-I", "-B", str(WORKER_DIR / "fx_enhance_cli.py")],
            input=payload,
            capture_output=True,
            text=True,
            check=True,
        )
        res = json.loads(proc.stdout.strip().splitlines()[-1])
        self.assertTrue(res["ok"])
        self.assertFalse(res["used_llm"])
        self.assertIn("glowing blue portal", res["enhanced_prompt"])
        self.assertEqual(res["edit_intent"], "replace")

    def test_detect_edit_intent_preserve_vs_replace(self) -> None:
        # Additive / VFX-on-existing-plate prompts -> preserve original structures!
        self.assertEqual(
            detect_edit_intent("the clock tower is burning heavily and emitting a lot of dense smoke", "masked_region"),
            "preserve",
        )
        self.assertEqual(
            detect_edit_intent("the clock tower becomes engulfed in roaring flames", "masked_region"),
            "preserve",
        )
        self.assertEqual(
            detect_edit_intent("do not replace the building, just add intense fire and smoke", "masked_region"),
            "preserve",
        )
        self.assertEqual(
            detect_edit_intent("add heavy rain and wet puddles on the cobblestones", "global_v2v"),
            "preserve",
        )
        self.assertEqual(
            detect_edit_intent("change the weather to a heavy thunderstorm with lightning", "global_v2v"),
            "preserve",
        )
        self.assertEqual(
            detect_edit_intent("make the headlights turn on and shine into the fog", "masked_region"),
            "preserve",
        )
        # Explicit replacement / swap / removal / transform-into prompts (including inflections!) -> replace!
        self.assertEqual(
            detect_edit_intent("replace the clock tower with a futuristic cyberpunk glass tower", "masked_region"),
            "replace",
        )
        self.assertEqual(
            detect_edit_intent("turning the clock tower into a glowing crystal spire", "masked_region"),
            "replace",
        )
        self.assertEqual(
            detect_edit_intent("replaced with a modern glass skyscraper", "masked_region"),
            "replace",
        )
        self.assertEqual(
            detect_edit_intent("change the building to glass and steel", "masked_region"),
            "replace",
        )
        self.assertEqual(
            detect_edit_intent("remove the pedestrians from the square", "masked_region"),
            "replace",
        )
        self.assertEqual(
            detect_edit_intent("turn the scene into a snowy winter night", "global_v2v"),
            "replace",
        )
        # full_synth_in_mask always forces replace intent
        self.assertEqual(
            detect_edit_intent("the clock tower is burning heavily", "masked_region", full_synth_in_mask=True),
            "replace",
        )
        # Deterministic expand respects preserve, replace (without meta-verb leak!), and removal (clean-plate!)
        t = {"motion": "gentle handheld camera movement"}
        p_out = deterministic_expand("clock tower burning with dense smoke", "masked_region", t, edit_intent="preserve")
        r_out = deterministic_expand("replace the clock tower with a cyberpunk glass tower", "masked_region", t, edit_intent="replace")
        rm_out = deterministic_expand("remove the pedestrians from the square", "masked_region", t, edit_intent="replace")
        self.assertIn("remain completely identical", p_out)
        self.assertIn("cyberpunk glass tower", r_out)
        self.assertNotIn("replace the clock tower", r_out.lower())
        self.assertIn("clean plate", rm_out.lower())
        self.assertNotIn("pedestrians", rm_out.lower())

    def test_cancel_during_daemon_unload_never_spawns_popen(self) -> None:
        from unittest import mock
        import fx_job

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            sock = root / "fx.sock"
            meta = Path(str(sock) + ".json")
            eng = root / "ltxfx_engine"
            eng.write_bytes(b"bin")
            meta.write_text(json.dumps({
                "model_dir": str(root / "old_models"),
                "staging_dir": str(root / "stage"),
                "prompt_cache_dir": str(root / "pc"),
                "engine_id": "stale-id",
            }), encoding="utf-8")

            cancelled = {"v": False}

            class FakeProgress:
                def cancelled(self): return cancelled["v"]
                def log(self, _m): pass
                def update(self, **_kw): pass

            def fake_unload(_sock, _is_cancelled):
                cancelled["v"] = True

            with mock.patch.object(fx_job, "_wait_for_daemon", return_value=True), \
                 mock.patch.object(fx_job, "_unload_daemon", side_effect=fake_unload), \
                 mock.patch.object(fx_job.subprocess, "Popen") as mock_popen:
                with self.assertRaisesRegex(RuntimeError, "cancelled"):
                    fx_job.ensure_engine_daemon(
                        engine_bin=eng,
                        sock_path=sock,
                        model_dir=root / "models",
                        staging_dir=root / "stage",
                        prompt_cache_dir=root / "pc",
                        log_path=root / "fx.log",
                        progress=FakeProgress(),
                    )
                mock_popen.assert_not_called()

    def test_fx_capture_fusion_lua_and_parsing(self) -> None:
        from unittest import mock
        import fx_capture_fusion as fcf

        lua = fcf.render_lua("resolve", "abc123def456", "fxcap-tok-1", 0, 118, custom_range=False)
        self.assertIn('bmd.scriptapp("Resolve", "localhost")', lua)
        self.assertIn("com.creativevideotips.ltx.fx", lua)
        self.assertIn('node:SetInput("captureToken", "fxcap-tok-1")', lua)
        self.assertIn("COMPN_GlobalEnd", lua)
        self.assertIn("comp:Render(", lua)
        self.assertIn('node:SetInput("captureToken", "")', lua)

        lua_custom = fcf.render_lua("fusion", "abc123def456", "fxcap-tok-2", 10, 50, custom_range=True)
        self.assertIn('bmd.scriptapp("Fusion", "localhost")', lua_custom)
        self.assertNotIn("COMPN_GlobalEnd", lua_custom)

        parsed = fcf.parse_output("banner line\nLTXFX RANGE 0 117\nLTXFX RENDERED\n")
        self.assertEqual(parsed, ["RANGE 0 117", "RENDERED"])

        class FakeCompleted:
            def __init__(self, stdout: str, stderr: str = ""):
                self.stdout = stdout
                self.stderr = stderr

        with mock.patch.object(fcf.subprocess, "run", return_value=FakeCompleted("LTXFX NOHOST\n")):
            lines, problem = fcf.run_fuscript("/fake/fuscript", lua, "resolve", 5.0)
            self.assertEqual(lines, ["NOHOST"])
            self.assertIn("External scripting", problem)

        with mock.patch.object(fcf.subprocess, "run", return_value=FakeCompleted("LTXFX RANGE 0 117\nLTXFX RENDERED\n")):
            lines, problem = fcf.run_fuscript("/fake/fuscript", lua, "resolve", 5.0)
            self.assertEqual(problem, "")
            self.assertEqual(lines, ["RANGE 0 117", "RENDERED"])


if __name__ == "__main__":
    unittest.main()
