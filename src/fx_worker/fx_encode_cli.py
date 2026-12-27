#!/usr/bin/env python3
"""Isolated Stage-B child process: encode enhanced prompt with native LTX-2.5 Gemma-4 12B + connector.

Runs inside ltx2-mlx/.venv/bin/python -I -B with HF_HUB_OFFLINE=1, TRANSFORMERS_OFFLINE=1.
Reads single JSON object from stdin, writes [1, 1024, 4096] BF16 video_context safetensors to
`out_tmp_path`, emits single JSON line to stdout, and exits so macOS reclaims 100% of ~20 GB RAM.
"""
from __future__ import annotations

import gc
import json
import os
import sys
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["LTX2_GEMMA_MAX_LENGTH"] = "1024"


def main() -> int:
    try:
        payload = json.loads(sys.stdin.read())
        final_prompt = str(payload.get("final_prompt", "")).strip()
        model_dir = Path(str(payload.get("model_dir", "")))
        out_tmp = Path(str(payload.get("out_tmp_path", "")))
        if not final_prompt:
            raise ValueError("Empty final_prompt")
        if not (model_dir / "gemma4-12b-ltx-v1").is_dir():
            raise FileNotFoundError(f"Missing gemma4-12b-ltx-v1 in {model_dir}")
        if not (model_dir / "connector.safetensors").is_file():
            raise FileNotFoundError(f"Missing connector.safetensors in {model_dir}")

        runtime_root = model_dir / "runtime" / "ltx2-mlx"
        for sub in ("packages/ltx-core-mlx/src", "packages/ltx-pipelines-mlx/src"):
            p = str(runtime_root / sub)
            if p not in sys.path:
                sys.path.insert(0, p)

        import mlx.core as mx
        from ltx_pipelines_mlx.utils.blocks import PromptEncoder

        encoder = PromptEncoder(str(model_dir))
        try:
            video_embeds, _audio_embeds = encoder(final_prompt)
            mx.eval(video_embeds)
            video_bf16 = video_embeds.astype(mx.bfloat16)
            mx.eval(video_bf16)

            if video_bf16.ndim != 3 or video_bf16.shape[0] != 1 or video_bf16.shape[2] != 4096:
                raise RuntimeError(f"Unexpected Gemma-4 embedding shape: {video_bf16.shape}")
            if not bool(mx.all(mx.isfinite(video_bf16)).item()):
                raise RuntimeError("Gemma-4 produced non-finite prompt embeddings")

            if os.path.lexists(out_tmp):
                raise RuntimeError(f"Refusing to overwrite existing temp file: {out_tmp}")
            old_umask = os.umask(0o077)
            try:
                mx.save_safetensors(str(out_tmp), {"video_context": video_bf16})
            finally:
                os.umask(old_umask)
            fd = os.open(str(out_tmp), os.O_RDONLY | os.O_NOFOLLOW)
            try:
                os.fchmod(fd, 0o600)
            finally:
                os.close(fd)
            shape_list = list(video_bf16.shape)
        finally:
            try:
                encoder.free()
            except Exception:
                pass
            del encoder
            gc.collect()
            mx.clear_cache()

        sys.stdout.write(json.dumps({"ok": True, "shape": shape_list}, ensure_ascii=False) + "\n")
        sys.stdout.flush()
        return 0
    except Exception as exc:
        sys.stdout.write(json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False) + "\n")
        sys.stdout.flush()
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
