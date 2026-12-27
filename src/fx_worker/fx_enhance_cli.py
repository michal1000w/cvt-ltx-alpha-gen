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
            f"A dramatic photorealistic cinematic wide shot showcasing {clean_body} in vivid, unmistakable detail. "
            f"Rich physical textures, natural light interaction, realistic atmospheric depth, and smooth continuous "
            f"camera movement unfold with crisp filmic realism."
        )
    if fx_mode == "background_replace":
        return (
            f"Behind the intact foreground subject stretches {clean_body}, rendered vividly with realistic scale, "
            f"natural perspective, and atmospheric depth. Consistent lighting direction, subtle edge spill, and "
            f"{motion} blend the new environment seamlessly into the live-action plate."
        )
    if fx_mode == "masked_region":
        return (
            f"The existing subject in the live-action footage remains intact in exact position and shape while vividly "
            f"featuring {clean_body} at full dramatic visual intensity. Dynamic lighting, glowing highlights, natural "
            f"shadows, and realistic motion integrate seamlessly with the surrounding plate and {motion}."
        )
    if fx_mode == "first_frame_i2v":
        return (
            f"Continuing seamlessly from the exact opening frame, {clean_body} unfolds vividly with fluid physically "
            f"grounded motion, natural lighting and reflections, and crisp photorealistic film texture."
        )
    # global_v2v
    return (
        f"The exact scene, buildings, subjects, and camera layout remain locked in place while dramatically "
        f"transformed into {clean_body} at full cinematic visual intensity. Physically believable light, reflections, "
        f"shadows, atmospheric particles, and {motion} preserve crisp photorealistic live-action realism."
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
    if fx_mode == "text_to_video":
        sys_prompt = (
            "You are an expert Hollywood cinematographer writing a direct video generation prompt for LTX-2.5. "
            "Convert the short idea inside <user_request> into ONE punchy, vivid cinematic paragraph "
            "(3 to 4 sentences, present tense, plain prose only, no markdown, no bullets, no headings, no quotes). "
            "Describe the complete visible scene directly on camera with concrete physical textures, dramatic lighting, "
            "atmospheric depth, natural motion, and photorealistic film texture. NEVER use editing meta-verbs."
        )
    else:
        sys_prompt = (
            "You are an expert Hollywood VFX supervisor writing a direct video generation prompt for LTX-2.5. "
            "Convert the short user VFX request inside <user_request> into ONE punchy, vivid cinematic paragraph "
            "(3 to 4 sentences, present tense, plain prose only, no markdown, no bullets, no headings, no quotes). "
            "STRICT RULES:\n"
            "1. VFX-FIRST INTENSITY: Sentence 1 MUST immediately and vividly describe the exact visual effect requested "
            "by the user at FULL dramatic intensity (e.g. roaring flames, thick billowing black smoke, glowing neon lights, "
            "dense falling snow). NEVER dilute, soften, or bury the user's effect behind generic weather or daylight filler.\n"
            "2. ZERO HALLUCINATED OBJECTS OR MATERIALS: NEVER invent buildings, skyscrapers, vehicles, cars, taxis, people, "
            "or specific material types that the user did NOT explicitly ask for (e.g. NEVER add 'skyscrapers', 'taxis', "
            "'cars', 'steel', or 'wet metal and glass' unless written in <user_request>). Refer only to 'the existing "
            "buildings', 'the existing tower', 'the existing street', or 'the existing subject' so the real footage's "
            "architecture and people remain 100% unchanged underneath the effect.\n"
            "3. STRICT ALIGNMENT: Explicitly keep the exact existing architecture, windows, silhouette, and camera framing "
            "intact while the requested visual effect erupts from, coats, illuminates, or envelops them.\n"
            "4. NO META-VERBS: Describe only the final visible filmed scene directly on camera (never write 'replaces', "
            "'adds', 'removes', 'transforms', 'edits', or 'captures')."
        )
    mode_hint = {
        "masked_region": "Localized VFX applied directly to the existing subject inside the plate (preserve exact subject structure & silhouette, let the requested FX shine at full intensity)",
        "background_replace": "Foreground subject preserved intact in front of the new background environment",
        "global_v2v": "Whole-frame video-to-video scene/lighting/weather/style change keeping all existing buildings, subjects, and camera layout locked in place",
        "first_frame_i2v": "Continuous live-action animation starting directly from the opening frame",
        "text_to_video": "Complete standalone cinematic scene generated from scratch",
    }.get(fx_mode, "Live-action video VFX shot")

    ctx_parts = [
        f"Shot type: {mode_hint}",
        f"Camera motion: {telemetry.get('motion', 'steady')}",
    ]
    # Only include ambient plate lighting for non-localized modes or as secondary backdrop context
    # so overcast daylight never suppresses glowing fire/neon/energy FX!
    if fx_mode in ("background_replace", "first_frame_i2v"):
        ctx_parts.append(f"Ambient plate lighting: {telemetry.get('lighting', 'natural')}")
        ctx_parts.append(f"Ambient color tone: {telemetry.get('warmth', 'balanced')}")
    elif fx_mode == "masked_region":
        ctx_parts.append(f"Surrounding backdrop (secondary; do NOT tone down FX brightness): {telemetry.get('lighting', 'natural')}")

    safe_raw = re.sub(r"</?user_request>", "", raw_prompt, flags=re.IGNORECASE).strip()
    user_msg = (
        "Shot context:\n- " + "\n- ".join(ctx_parts) + "\n\n"
        f"<user_request>\n{safe_raw}\n</user_request>\n\n"
        "Write the punchy 3-4 sentence LTX-2.5 VFX scene description:"
    )
    msgs = [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": user_msg},
    ]
    chat_prompt = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    # Strictly greedy (temp=0.0) for 100% deterministic prompt caching!
    sampler = make_sampler(temp=0.0)
    out = generate(model, tokenizer, prompt=chat_prompt, max_tokens=140, sampler=sampler, verbose=False)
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
        raw_enh_dir = str(payload.get("enhancer_dir", "")).strip()
        enhancer_dir = Path(raw_enh_dir) if raw_enh_dir else None

        if not raw_prompt:
            raise ValueError("Empty raw_prompt")

        enhanced = None
        used_llm = False
        if enhancer_dir is not None and enhancer_dir.is_dir():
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
