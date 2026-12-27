#!/usr/bin/env python3
"""Isolated Stage-A child process: build or enhance LTX-2.5 single-camera-plate compositing prompt.

When raw_hint is empty, returns a deterministic <5 ms photographic lighting/harmonization description
derived directly from Background + Foreground telemetry (zero LLM cold-start stall!).
When raw_hint is non-empty and Qwen2.5-3B-Instruct-4bit is installed, expands it deterministically
(temp=0.0) into a cohesive single-plate relighting prompt, with instant deterministic fallback.
"""
from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"


def deterministic_compose_prompt(raw_hint: str, telemetry: dict) -> str:
    lighting = str(telemetry.get("lighting", "natural cinematic lighting"))
    warmth = str(telemetry.get("warmth", "balanced color tone"))
    key_dir = str(telemetry.get("key_dir", "ambient directional light"))
    contrast = str(telemetry.get("contrast", "natural film contrast"))
    hint_clean = " ".join(str(raw_hint or "").strip().split())
    hint_clean = re.sub(r"</?user_request>", "", hint_clean, flags=re.IGNORECASE).strip(" .")

    base = (
        f"A single cohesive live-action film shot photographed with one camera and lens. "
        f"The foreground subject is naturally integrated into the surrounding environment under {lighting} "
        f"with a {warmth} palette, {key_dir}, and {contrast}. "
        f"Soft optical light wrap illuminates the silhouette edges, directional highlights and ambient bounce "
        f"match the background surfaces, grounded contact shadows and subtle reflections anchor the subject "
        f"naturally, and black levels, color temperature, saturation, depth of field, and fine film grain match seamlessly."
    )
    if hint_clean:
        return f"{base} Additional lighting and atmosphere detail: {hint_clean}."
    return base


def enhance_hint_with_qwen(raw_hint: str, telemetry: dict, enhancer_dir: Path) -> str | None:
    if not raw_hint.strip() or not (enhancer_dir / "config.json").is_file():
        return None
    try:
        import mlx.core as mx
        from mlx_lm import generate, load
        from mlx_lm.sample_utils import make_sampler
    except Exception:
        return None

    model, tokenizer = load(str(enhancer_dir), tokenizer_config={"local_files_only": True})
    sys_prompt = (
        "You are a senior VFX compositing supervisor writing a photographic lighting description for LTX-2.5. "
        "Describe ONE cohesive live-action camera plate where the foreground subject belongs physically inside "
        "the background environment, incorporating the artist's lighting hint inside <user_request>. "
        "Output ONE flowing paragraph (3 to 4 sentences, present tense, plain prose, no markdown, no quotes). "
        "Focus strictly on lighting direction, rim light, ambient bounce, shadows, reflections, black levels, "
        "color temperature, saturation, and film grain. NEVER change the subject's identity, pose, or clothing."
    )
    safe_hint = re.sub(r"</?user_request>", "", raw_hint, flags=re.IGNORECASE).strip()
    ctx = (
        f"Background lighting: {telemetry.get('lighting', 'natural')}\n"
        f"Color tone: {telemetry.get('warmth', 'balanced')}\n"
        f"Key direction: {telemetry.get('key_dir', 'ambient')}\n"
        f"Contrast: {telemetry.get('contrast', 'balanced')}\n\n"
        f"<user_request>\n{safe_hint}\n</user_request>\n\n"
        "Write the single-plate lighting harmonization description:"
    )
    msgs = [{"role": "system", "content": sys_prompt}, {"role": "user", "content": ctx}]
    chat_prompt = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    sampler = make_sampler(temp=0.0)
    out = generate(model, tokenizer, prompt=chat_prompt, max_tokens=150, sampler=sampler, verbose=False)
    del model, tokenizer
    mx.clear_cache()

    text = " ".join(str(out).strip().split()).strip('"\'')
    text = re.sub(r"</?user_request>", "", text, flags=re.IGNORECASE).strip()
    if len(text) < 25 or "cannot fulfill" in text.lower() or "i'm sorry" in text.lower():
        return None
    if len(text.encode("utf-8")) > 4096:
        text = text.encode("utf-8")[:4096].decode("utf-8", errors="ignore").strip()
    return text


def main() -> int:
    try:
        payload = json.loads(sys.stdin.read())
        raw_hint = str(payload.get("raw_hint", "")).strip()
        telemetry = payload.get("telemetry") or {}
        enhancer_dir = Path(str(payload.get("enhancer_dir", "")))
        use_llm = bool(payload.get("use_llm", True))

        enhanced = None
        source = "deterministic"
        if use_llm and raw_hint and enhancer_dir.is_dir():
            enhanced = enhance_hint_with_qwen(raw_hint, telemetry, enhancer_dir)
            if enhanced:
                source = "qwen2.5-3b"
        if not enhanced:
            enhanced = deterministic_compose_prompt(raw_hint, telemetry)
        sys.stdout.write(json.dumps({"ok": True, "enhanced_prompt": enhanced, "source": source}, ensure_ascii=False) + "\n")
        sys.stdout.flush()
        return 0
    except Exception as exc:
        sys.stdout.write(json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False) + "\n")
        sys.stdout.flush()
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
