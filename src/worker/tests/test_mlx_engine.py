"""Host/MLX boundary tests that run without an Apple GPU or MLX installed."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

WORKER = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WORKER))
from ltxag_worker import colour, mlx_engine, padding


class MlxFramesTest(unittest.TestCase):
    def test_guide_stays_aligned_with_rgb_after_hold_and_padding(self):
        raw = np.zeros((4, 35, 47, 4), np.float32)
        for f in range(4):
            raw[f, 3:31, 5:40, :] = f / 4
        frames, guide, crop = mlx_engine.prepare_frames(raw, colour.Converter("Bypass"), 4)
        np.testing.assert_array_equal(frames[..., 0], guide)
        self.assertEqual(frames.shape, (17, 64, 64, 3))
        n, top, left, h, w = crop
        restored = padding.crop(guide[padding.held_output_indices(n, 4)], n, top, left, h, w)
        np.testing.assert_array_equal(restored, raw[..., 3])

    def test_area_mask_preserves_soft_values_and_first_frame(self):
        guide = np.zeros((17, 64, 64), np.float32)
        guide[0, :32, :32] = 0.12345
        guide[1:9, 32:, 32:] = np.arange(8, dtype=np.float32)[:, None, None] / 8
        guide[9:, :, :] = 0.6
        mask = mlx_engine.latent_guide_mask(guide).reshape(3, 2, 2)
        self.assertAlmostEqual(float(mask[0, 0, 0]), 0.12345, places=5)
        self.assertAlmostEqual(float(mask[1, 1, 1]), 0.4375, places=5)
        np.testing.assert_allclose(mask[2], 0.6, atol=1e-6)
        self.assertEqual(float(mask[0, 1, 1]), 0.0)

    def test_rejects_held_chunk_over_model_limit(self):
        with self.assertRaisesRegex(ValueError, "145"):
            mlx_engine.prepare_frames(np.zeros((40, 32, 32, 3)), colour.Converter("Bypass"), 4)

    def test_rejects_unpadded_mask(self):
        with self.assertRaises(ValueError):
            mlx_engine.latent_guide_mask(np.zeros((8, 32, 32)))


class MlxSetupTest(unittest.TestCase):
    def make_pack(self, root):
        for name in mlx_engine.REQUIRED_FILES:
            p = root / name
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(b"test")
        (root / "config.json").write_text(json.dumps({"model_version": "2.5.0"}))
        (root / "gemma4-12b-ltx-v1/model.safetensors.index.json").write_text(
            json.dumps({"weight_map": {"layer.weight": "model-00001.safetensors"}}))
        (root / "gemma4-12b-ltx-v1/model-00001.safetensors").write_bytes(b"weights")

    def test_missing_adapter_and_text_shards_fail_before_gpu_import(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.make_pack(root)
            self.assertEqual(mlx_engine.validate_model_dir(tmp), root)
            (root / "loras" / mlx_engine.LORA_NAME).unlink()
            with self.assertRaisesRegex(FileNotFoundError, "alpha-gen"):
                mlx_engine.validate_model_dir(tmp)
            (root / "loras" / mlx_engine.LORA_NAME).write_bytes(b"adapter")
            (root / "gemma4-12b-ltx-v1/model-00001.safetensors").unlink()
            with self.assertRaisesRegex(FileNotFoundError, "shard"):
                mlx_engine.validate_model_dir(tmp)

    def test_embedding_cache_identity_tracks_text_weights(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.make_pack(root)
            before = mlx_engine.embedding_identity(root)
            (root / "connector.safetensors").write_bytes(b"replacement connector")
            self.assertNotEqual(mlx_engine.embedding_identity(root), before)

    def test_worker_import_and_error_reporting_do_not_require_torch(self):
        code = ("import sys; sys.path.insert(0, sys.argv[1]); import ltx_worker; "
                "assert 'torch' not in sys.modules; "
                "assert ltx_worker.classify(RuntimeError('Metal out of memory'))[0] == 'oom'; "
                "assert ltx_worker.classify(FileNotFoundError('model'))[0] == 'input'; "
                "assert 'torch' not in sys.modules")
        subprocess.run([sys.executable, "-I", "-B", "-c", code, str(WORKER)], check=True)


if __name__ == "__main__":
    unittest.main()
