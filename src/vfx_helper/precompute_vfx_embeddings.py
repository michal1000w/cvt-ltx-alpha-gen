"""One-time offline Gemma-4 12B prompt embedding precomputer for LTX-2.5 VFX Suite.

Loads the local MLX Gemma-4 12B text encoder + connector ONCE via ltx-2-mlx's
PromptEncoder, encodes the 6 official Lightricks IC-LoRA neutral trigger prompts
into `<model_dir>/embeddings/vfx-<task>-prompt-emb.safetensors` (BF16,
shape [1, 1024, 4096]), and frees Gemma-4 completely so inference runs at 0 ms
text-encoding overhead in the native C++20 MLX engine.

Usage:
  <ltx2-mlx-venv-python> -I -B precompute_vfx_embeddings.py --model-dir <dir> [--force]
"""

from __future__ import annotations

import argparse
import gc
import os
import sys
import time
from pathlib import Path

VFX_PROMPTS: dict[str, tuple[str, str]] = {
    "restore": (
        "vfx-restore-prompt-emb.safetensors",
        "Restored clean high-resolution photorealistic footage with natural realistic color, "
        "sharp photographic detail, crisp faces and textures, clean edges, natural subtle grain, "
        "preserving original framing, subject identity, lighting, and motion dynamics.",
    ),
    "decompression": (
        "vfx-decompression-prompt-emb.safetensors",
        "Reference shows a real-world scene, heavily compressed with visible macroblocking, "
        "chroma bleed, and ringing artifacts. Edited shows the same scene restored to high quality "
        "with sharp detail, clean edges, and no compression artifacts. ENHANCE QUALITY clean "
        "photorealistic high-bitrate video with sharp natural textures and clean edges. "
        "Subject identity, framing, and background geometry are identical to the reference; "
        "only compression artifacts and image quality differ between reference and edited.",
    ),
    "deblur": (
        "vfx-deblur-prompt-emb.safetensors",
        "Reference shows a real-world scene, heavily out of focus with soft defocused blur and "
        "no fine detail. Edited shows the same scene in sharp focus with crisp detail and clean edges. "
        "DEBLUR crisp in-focus photorealistic video with sharp fine surface textures and clean edges. "
        "Subject identity, framing, and background geometry are identical to the reference; "
        "only focus and sharpness differ between reference and edited.",
    ),
    "refinedetails": (
        "vfx-refinedetails-prompt-emb.safetensors",
        "sharp photographic detail, crisp natural texture, fine surface detail, clean edges, "
        "natural film grain, high resolution footage",
    ),
    "colorization": (
        "vfx-colorization-prompt-emb.safetensors",
        "Reference shows a real-world scene rendered in black and white grayscale monochrome. "
        "Edited shows the same scene with rich vivid natural colors restored. "
        "COLORIZE the entire scene in full natural color with warm sunlight, natural brown wood, "
        "green foliage, blue sky, rich colorful fabrics, warm natural skin tones, and realistic "
        "color saturation across every object, surface, shadow, and highlight. Subject identity, "
        "framing, and background geometry are identical to the reference; only color information "
        "differs between reference and edited.",
    ),
    "cleanplate": (
        "vfx-cleanplate-prompt-emb.safetensors",
        "An empty clean plate of the exact same location: identical background, environment, "
        "structures, surfaces, shadows, and lighting as the source video, with no people, no humans, "
        "no figures, no vehicles, and no body parts such as faces, arms, hands or legs anywhere "
        "in the frame. No cast shadows or reflections of removed subjects. Static photorealistic "
        "footage, natural light, high detail.",
    ),
}


def main() -> int:
    ap = argparse.ArgumentParser(description="Precompute 6 real Gemma-4 prompt embeddings for LTX-2.5 VFX Suite")
    ap.add_argument("--model-dir", required=True, help="LTX-2.5 MLX model directory containing gemma4-12b-ltx-v1/")
    ap.add_argument("--tasks", default="all", help="Comma-separated task list or 'all'")
    ap.add_argument("--force", action="store_true", help="Recompute even if embedding files already exist")
    args = ap.parse_args()

    root = Path(args.model_dir).expanduser().resolve()
    emb_dir = root / "embeddings"
    emb_dir.mkdir(parents=True, exist_ok=True)

    selected = list(VFX_PROMPTS.keys()) if args.tasks.strip().lower() == "all" else [
        t.strip().lower() for t in args.tasks.split(",") if t.strip()
    ]
    todo = []
    for task in selected:
        if task not in VFX_PROMPTS:
            raise ValueError(f"Unknown VFX task: {task}")
        fname, prompt = VFX_PROMPTS[task]
        out_path = emb_dir / fname
        if args.force or not out_path.is_file() or out_path.stat().st_size < 1024:
            todo.append((task, out_path, prompt))

    if not todo:
        print("[vfx-embeddings] All requested embeddings already exist; nothing to compute.", flush=True)
        return 0

    if not (root / "gemma4-12b-ltx-v1" / "config.json").is_file() or not (root / "connector.safetensors").is_file():
        print("[vfx-embeddings] Gemma-4 12B or connector.safetensors missing in model-dir; skipping.", flush=True)
        return 1

    os.environ["LTX2_GEMMA_MAX_LENGTH"] = "1024"
    import mlx.core as mx
    from ltx_pipelines_mlx.utils.blocks import PromptEncoder

    t0 = time.monotonic()
    print(f"[vfx-embeddings] Loading Gemma-4 12B + connector from {root}...", flush=True)
    encoder = PromptEncoder(root)
    try:
        for task, out_path, prompt in todo:
            ts = time.monotonic()
            video, audio = encoder(prompt)
            mx.eval(video, audio)
            if not bool(mx.all(mx.isfinite(video))) or not bool(mx.all(mx.isfinite(audio))):
                raise RuntimeError(f"Non-finite Gemma-4 embedding produced for task={task}")
            tmp = str(out_path) + f".{os.getpid()}.tmp.safetensors"
            try:
                mx.save_safetensors(
                    tmp,
                    {"video_encoding": video, "audio_encoding": audio},
                    metadata={"task": task, "backend": "mlx", "prompt": prompt},
                )
                os.replace(tmp, out_path)
            finally:
                if os.path.exists(tmp):
                    os.unlink(tmp)
            print(
                f"[vfx-embeddings] Saved {out_path.name} shape={tuple(video.shape)} dtype={video.dtype} "
                f"in {time.monotonic() - ts:.2f}s",
                flush=True,
            )
    finally:
        encoder.free()
        gc.collect()
        mx.clear_cache()

    print(f"[vfx-embeddings] Completed {len(todo)} embedding(s) in {time.monotonic() - t0:.2f}s.", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
