#!/usr/bin/env python3
"""Isolated Stage-A child process: expand short user VFX prompt into LTX-2.5 cinematic prose.

Runs inside ltx2-mlx/.venv/bin/python -I -B with HF_HUB_OFFLINE=1, TRANSFORMERS_OFFLINE=1.
Reads single JSON object from stdin, writes single JSON object to stdout, then exits so the
OS kernel deterministically reclaims 100% of Metal / Python memory.
"""
from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"


def deterministic_expand(raw_prompt: str, fx_mode: str, telemetry: dict) -> str:
    lighting = telemetry.get("lighting", "natural cinematic lighting")
    warmth = telemetry.get("warmth", "balanced color tone")
    motion = telemetry.get("motion", "steady camera framing")
    mask_desc = telemetry.get("mask_desc", "")
    clean = " ".join(raw_prompt.strip().split())
    # Strip leading imperative meta-verbs like "add ", "replace background with ", "remove "
    clean_body = re.sub(
        r"^(please\s+)?(add|put|place|insert|create|generate|make|turn\s+(it|this|the\s+scene)\s+into|change\s+(the\s+)?background\s+to|replace\s+(the\s+)?background\s+with|replace\s+with|remove\s+the)\s+",
        "",
        clean,
        flags=re.IGNORECASE,
    ).strip(" .")
    if not clean_body:
        clean_body = clean

    if fx_mode == "text_to_video":
        return (
            f"A cinematic wide shot featuring {clean_body}. Rich surface textures, physically accurate light and shadow, "
            f"natural atmospheric depth, and smooth continuous camera movement unfold with crisp photorealistic detail "
            f"and subtle filmic grain."
        )
    if fx_mode == "background_replace":
        return (
            f"A photorealistic film shot with {motion} and {lighting} in a {warmth} palette. "
            f"Behind the foreground subject stretches {clean_body}, rendered with consistent perspective, matching "
            f"lighting direction, natural atmospheric haze, subtle edge spill, and realistic depth of field."
        )
    if fx_mode == "masked_region":
        loc = f"In the {mask_desc} of the scene, " if mask_desc else "Within the scene, "
        return (
            f"A photorealistic live-action shot with {motion}, {lighting}, and a {warmth} palette. "
            f"{loc}{clean_body} appears seamlessly integrated into the environment, casting natural shadows and "
            f"realistic reflections onto surrounding surfaces with matching camera grain and lens focus."
        )
    if fx_mode == "first_frame_i2v":
        return (
            f"Continuing seamlessly from the opening frame with {lighting} and a {warmth} palette, {clean_body} "
            f"unfolds with fluid physically grounded motion, consistent lighting, natural reflections, and crisp "
            f"filmic realism."
        )
    # global_v2v
    return (
        f"A photorealistic live-action shot with {motion}, re-lit and styled as {clean_body}. "
        f"Every architectural line, surface, and motion follows the original scene geometry naturally with "
        f"physically believable shadows, reflections, atmospheric depth, and clean cinematic film texture."
    )


def enhance_with_qwen(raw_prompt: str, fx_mode: str, telemetry: dict, enhancer_dir: Path) -> str | None:
    if not (enhancer_dir / "config.json").is_file():
        return None
    try:
        import mlx.core as mx
        from mlx_lm import generate, load
        from mlx_lm.sample_utils import make_sampler
    except Exception:
        return None

    model, tokenizer = load(str(enhancer_dir), tokenizer_config={"local_files_only": True})
    sys_prompt = (
        "You are an expert VFX supervisor writing a direct video description prompt for the LTX-2.5 video model. "
        "Convert the short VFX idea inside <user_request> into ONE single flowing cinematic paragraph "
        "(4 to 5 sentences, present tense, plain prose only, no markdown, no bullets, no headings, no quotes). "
        "CRITICAL RULE: Describe ONLY the final visible scene as filmed directly on camera. NEVER use editing "
        "meta-verbs such as 'replaces', 'adds', 'removes', 'transforms', 'edits', or 'capture'. "
        "Specify concrete physical textures, light direction, shadows, reflections, atmospheric depth, "
        "camera continuity, and natural photorealistic film texture."
    )
    mode_hint = {
        "masked_region": "Localized VFX element seamlessly integrated into the live-action plate",
        "background_replace": "Foreground subject preserved in front of the new background environment",
        "global_v2v": "Whole-frame video-to-video environment/lighting/style change preserving layout and motion",
        "first_frame_i2v": "Continuous live-action animation starting directly from the opening frame",
        "text_to_video": "Complete standalone cinematic scene generated from scratch",
    }.get(fx_mode, "Live-action video VFX shot")

    ctx_parts = [
        f"Shot type: {mode_hint}",
        f"Plate lighting: {telemetry.get('lighting', 'natural')}",
        f"Color tone: {telemetry.get('warmth', 'balanced')}",
        f"Camera motion: {telemetry.get('motion', 'steady')}",
    ]
    if telemetry.get("mask_desc"):
        ctx_parts.append(f"Active region: {telemetry['mask_desc']}")

    safe_raw = re.sub(r"</?user_request>", "", raw_prompt, flags=re.IGNORECASE).strip()
    user_msg = (
        "Scene telemetry:\n- " + "\n- ".join(ctx_parts) + "\n\n"
        f"<user_request>\n{safe_raw}\n</user_request>\n\n"
        "Write the single-paragraph LTX-2.5 scene description:"
    )
    msgs = [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": user_msg},
    ]
    chat_prompt = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    # Strictly greedy (temp=0.0) for 100% deterministic prompt caching!
    sampler = make_sampler(temp=0.0)
    out = generate(model, tokenizer, prompt=chat_prompt, max_tokens=180, sampler=sampler, verbose=False)
    del model, tokenizer
    mx.clear_cache()

    text = " ".join(str(out).strip().split()).strip('"\'')
    if len(text) < 25 or "cannot fulfill" in text.lower() or "i'm sorry" in text.lower():
        return None
    # Strip any leaked XML tags
    text = re.sub(r"</?user_request>", "", text, flags=re.IGNORECASE).strip()
    if len(text.encode("utf-8")) > 4096:
        text = text.encode("utf-8")[:4096].decode("utf-8", errors="ignore").strip()
    return text


def main() -> int:
    try:
        payload = json.loads(sys.stdin.read())
        raw_prompt = str(payload.get("raw_prompt", "")).strip()
        fx_mode = str(payload.get("fx_mode", "global_v2v"))
        telemetry = dict(payload.get("telemetry", {}))
        enhancer_dir = Path(str(payload.get("enhancer_dir", "")))

        if not raw_prompt:
            raise ValueError("Empty raw_prompt")

        enhanced = None
        used_llm = False
        if enhancer_dir and enhancer_dir.is_dir():
            enhanced = enhance_with_qwen(raw_prompt, fx_mode, telemetry, enhancer_dir)
            used_llm = enhanced is not None

        if not enhanced:
            enhanced = deterministic_expand(raw_prompt, fx_mode, telemetry)

        sys.stdout.write(json.dumps({"ok": True, "enhanced_prompt": enhanced, "used_llm": used_llm}, ensure_ascii=False) + "\n")
        sys.stdout.flush()
        return 0
    except Exception as exc:
        sys.stdout.write(json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False) + "\n")
        sys.stdout.flush()
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
