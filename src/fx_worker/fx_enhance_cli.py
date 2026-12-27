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


_REPLACE_VERB_RE = re.compile(
    r"(?<!\bnot\s)(?<!\bnever\s)(?<!\bwithout\s)\b("
    r"replace[sd]?|replacing|swap(?:s|ped|ping)?|substitute[sd]?|substituting|"
    r"remove[sd]?|removing|delete[sd]?|deleting|erase[sd]?|erasing|clean\s+plate|instead\s+of"
    r")\b",
    flags=re.IGNORECASE,
)

# Bounded (<= 5 words, no clause/conjunction boundary, excluding phrasal verbs like "turn on/off") transform-into detector.
_TRANSFORM_INTO_RE = re.compile(
    r"(?<!\bnot\s)(?<!\bnever\s)(?<!\bwithout\s)\b"
    r"(?:turn(?:s|ed|ing)?(?!\s+(?:on|off|up|down|around|left|right|back|away)\b)|"
    r"transform(?:s|ed|ing)?|convert(?:s|ed|ing)?|morph(?:s|ed|ing)?)"
    r"(?:\s+(?!and\b|or\b|but\b|so\b|then\b)[^\s,.;:!?]+){0,5}\s+(?:into|to)\s+\S+",
    flags=re.IGNORECASE,
)

_CHANGE_OBJECT_RE = re.compile(
    r"(?<!\bnot\s)(?<!\bnever\s)(?<!\bwithout\s)\b(?:change[sd]?|changing)\s+"
    r"(?!(?:the\s+)?(?:weather|lighting|light|mood|atmosphere|sky|time\s+of\s+day|color|tone|grade)\b)"
    r"(?:[^\s,.;:!?]+\s+){1,6}(?:into|to)\s+\S+",
    flags=re.IGNORECASE,
)

_REMOVE_INTENT_RE = re.compile(
    r"(?<!\bnot\s)(?<!\bnever\s)(?<!\bwithout\s)\b("
    r"remove[sd]?|removing|delete[sd]?|deleting|erase[sd]?|erasing|clean\s+plate"
    r")\b",
    flags=re.IGNORECASE,
)

_NEGATION_GUARD_RE = re.compile(
    r"\b(?:do\s+not|don't|never|without)\s+(?:replace|replacing|swap|swapping|remove|removing|delete|deleting|erase|erasing|change|changing|turn|turning|transform|transforming)\b",
    flags=re.IGNORECASE,
)


def detect_edit_intent(raw_prompt: str, fx_mode: str, full_synth_in_mask: bool = False) -> str:
    """Classify whether a VFX request preserves the existing plate ('preserve') or replaces it ('replace').

    Default in MaskedRegion / GlobalV2V Guided Edit is 'preserve' so original structures, textures,
    and subjects stay 100% identical underneath added VFX (fire, smoke, rain, lighting, damage)
    unless the user explicitly asks to replace/swap/transform into something else or remove.
    """
    if full_synth_in_mask or fx_mode in ("text_to_video", "background_replace", "first_frame_i2v"):
        return "replace"
    text = " ".join(str(raw_prompt or "").strip().split())
    if not text:
        return "preserve"
    # Strip explicitly negated clauses like "do not replace the building" before scanning for replace verbs
    stripped = _NEGATION_GUARD_RE.sub("", text)
    if _REPLACE_VERB_RE.search(stripped) or _TRANSFORM_INTO_RE.search(stripped) or _CHANGE_OBJECT_RE.search(stripped):
        return "replace"
    return "preserve"


def deterministic_expand(
    raw_prompt: str,
    fx_mode: str,
    telemetry: dict,
    edit_intent: str | None = None,
) -> str:
    motion = telemetry.get("motion", "steady camera framing")
    intent = edit_intent if edit_intent in ("preserve", "replace") else detect_edit_intent(raw_prompt, fx_mode)
    clean = " ".join(raw_prompt.strip().split())
    is_removal = bool(_REMOVE_INTENT_RE.search(_NEGATION_GUARD_RE.sub("", clean)))

    # Strip leading imperative / replacement meta-verbs so only the target visual description remains
    clean_body = re.sub(
        r"^(please\s+)?(?:"
        r"replace(?:s|d)?\s+.+?\s+with|"
        r"swap(?:s|ped)?\s+.+?\s+(?:with|for)|"
        r"turn(?:s|ed|ing)?\s+.+?\s+into|"
        r"transform(?:s|ed|ing)?\s+.+?\s+into|"
        r"change[sd]?\s+(?:the\s+)?background\s+to|"
        r"add|put|place|insert|create|generate|make|replace\s+with|remove\s+the"
        r")\s+",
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
        if is_removal:
            return (
                f"A seamless, uncluttered live-action clean plate where the targeted area continues the natural "
                f"surrounding architecture, ground textures, shadows, and open atmosphere uninterrupted. "
                f"Every surrounding surface, lighting cue, perspective line, and {motion} matches the original plate."
            )
        if intent == "replace":
            return (
                f"Inside the targeted area of the live-action footage appears {clean_body} in crisp photorealistic "
                f"detail, while every surrounding structure, surface, sky, and camera perspective remains "
                f"100% identical to the original plate. Matched lighting direction, natural contact shadows, "
                f"atmospheric depth, and {motion} integrate the new element seamlessly."
            )
        return (
            f"The exact original subject and structures from the live-action footage remain completely identical "
            f"in shape, colors, materials, and silhouette while vividly experiencing {clean_body} "
            f"at full dramatic cinematic intensity. Dynamic light interaction, realistic particles, natural "
            f"shadows, and {motion} blend seamlessly into the unchanged surrounding plate."
        )
    if fx_mode == "first_frame_i2v":
        return (
            f"Continuing seamlessly from the exact opening frame, {clean_body} unfolds vividly with fluid physically "
            f"grounded motion, natural lighting and reflections, and crisp photorealistic film texture."
        )
    # global_v2v
    if intent == "replace":
        return (
            f"The scene layout and camera perspective unfold vividly as {clean_body} at full cinematic "
            f"visual intensity. Physically believable light, reflections, shadows, atmospheric depth, and "
            f"{motion} preserve crisp photorealistic live-action realism."
        )
    return (
        f"Every exact existing structure, subject, material color, and camera layout from the original live-action "
        f"plate remains completely identical in place while dramatically enveloped by {clean_body} at full "
        f"cinematic visual intensity. Physically believable light, reflections, shadows, atmospheric particles, "
        f"and {motion} preserve crisp photorealistic live-action realism."
    )


def enhance_with_qwen(
    raw_prompt: str,
    fx_mode: str,
    telemetry: dict,
    enhancer_dir: Path,
    edit_intent: str | None = None,
) -> str | None:
    if not (enhancer_dir / "config.json").is_file():
        return None
    try:
        import mlx.core as mx
        from mlx_lm import generate, load
        from mlx_lm.sample_utils import make_sampler
    except Exception:
        return None

    intent = edit_intent if edit_intent in ("preserve", "replace") else detect_edit_intent(raw_prompt, fx_mode)
    model, tokenizer = load(str(enhancer_dir), tokenizer_config={"local_files_only": True})
    if fx_mode == "text_to_video":
        sys_prompt = (
            "You are an expert Hollywood cinematographer writing a direct video generation prompt for LTX-2.5. "
            "Convert the short idea inside <user_request> into ONE punchy, vivid cinematic paragraph "
            "(3 to 4 sentences, present tense, plain prose only, no markdown, no bullets, no headings, no quotes). "
            "Describe the complete visible scene directly on camera with concrete physical textures, dramatic lighting, "
            "atmospheric depth, natural motion, and photorealistic film texture. NEVER use editing meta-verbs."
        )
    elif fx_mode == "background_replace":
        sys_prompt = (
            "You are an expert Hollywood VFX supervisor writing a direct video generation prompt for LTX-2.5. "
            "Convert the background replacement request inside <user_request> into ONE punchy, vivid cinematic paragraph "
            "(3 to 4 sentences, present tense, plain prose only, no markdown, no bullets, no headings, no quotes). "
            "STRICT RULES:\n"
            "1. NEW BACKGROUND ENVIRONMENT: Vividly describe the new background environment requested in <user_request> "
            "stretching behind the intact foreground subject with realistic scale, lighting direction, and atmospheric depth.\n"
            "2. KEEP FOREGROUND INTACT: Keep the existing foreground subject completely unchanged with natural edge spill "
            "and matching perspective.\n"
            "3. NO META-VERBS: Describe only the final visible filmed scene directly on camera (never write 'replaces', "
            "'swaps', 'adds', 'removes', 'transforms', 'edits', or 'captures')."
        )
    elif fx_mode == "first_frame_i2v":
        sys_prompt = (
            "You are an expert Hollywood cinematographer writing a direct image-to-video prompt for LTX-2.5. "
            "Convert the animation idea inside <user_request> into ONE punchy, vivid cinematic paragraph "
            "(3 to 4 sentences, present tense, plain prose only, no markdown, no bullets, no headings, no quotes). "
            "Describe fluid, physically grounded motion unfolding seamlessly from the exact opening frame, with "
            "natural lighting, reflections, and photorealistic film texture. NEVER use editing meta-verbs."
        )
    elif intent == "replace" and fx_mode == "global_v2v":
        sys_prompt = (
            "You are an expert Hollywood VFX supervisor writing a direct whole-frame video-to-video prompt for LTX-2.5. "
            "Convert the transformation request inside <user_request> into ONE punchy, vivid cinematic paragraph "
            "(3 to 4 sentences, present tense, plain prose only, no markdown, no bullets, no headings, no quotes). "
            "STRICT RULES:\n"
            "1. FULL-SCENE TRANSFORMATION: Vividly describe the transformed whole-frame scene requested in <user_request> "
            "at full cinematic intensity with concrete textures, lighting, and atmosphere.\n"
            "2. CAMERA & LAYOUT CONTINUITY: Maintain the original camera perspective, framing, and motion smoothly.\n"
            "3. NO META-VERBS: Describe only the final visible filmed scene directly on camera (never write 'replaces', "
            "'swaps', 'adds', 'removes', 'transforms', 'edits', or 'captures')."
        )
    elif intent == "replace":
        sys_prompt = (
            "You are an expert Hollywood VFX supervisor writing a direct video generation prompt for LTX-2.5. "
            "Convert the short user replacement or removal VFX request inside <user_request> into ONE punchy, vivid cinematic paragraph "
            "(3 to 4 sentences, present tense, plain prose only, no markdown, no bullets, no headings, no quotes). "
            "STRICT RULES:\n"
            "1. TARGETED REPLACEMENT / CLEAN-PLATE: If the user asks to replace an element, vividly describe ONLY the "
            "new replacement element at full photorealistic detail and scale. If the user asks to remove an element, "
            "describe the clean unobstructed background surface that naturally fills its space (never mention the removed object).\n"
            "2. KEEP SURROUNDINGS IDENTICAL: Explicitly keep all surrounding existing structures, ground, sky, "
            "perspective, and lighting outside the targeted region completely unchanged and matched to the live-action plate.\n"
            "3. ZERO EXTRA HALLUCINATIONS: Do NOT invent unrelated extra objects, vehicles, or people not requested.\n"
            "4. NO META-VERBS: Describe only the final visible filmed scene directly on camera (never write 'replaces', "
            "'swaps', 'adds', 'removes', 'transforms', 'edits', or 'captures')."
        )
    else:
        sys_prompt = (
            "You are an expert Hollywood VFX supervisor writing a direct video generation prompt for LTX-2.5. "
            "Convert the short user VFX request inside <user_request> into ONE punchy, vivid cinematic paragraph "
            "(3 to 4 sentences, present tense, plain prose only, no markdown, no bullets, no headings, no quotes). "
            "STRICT RULES:\n"
            "1. VFX-FIRST INTENSITY: Sentence 1 MUST immediately and vividly describe the exact visual effect requested "
            "by the user at FULL dramatic intensity (e.g. roaring bright orange flames, huge thick billowing dark smoke, "
            "glowing neon reflections, dense falling rain or snow). NEVER dilute or soften the requested effect.\n"
            "2. STRICT ORIGINAL PLATE PRESERVATION: The existing subject, structures, colors, textures, surfaces, "
            "and environment MUST remain 100% identical to the original live-action footage underneath the effect. "
            "NEVER redesign, darken, age, or turn an existing subject into a different object or silhouette.\n"
            "3. ZERO HALLUCINATED OBJECTS OR MATERIALS: NEVER invent extra objects, buildings, vehicles, people, "
            "or materials that the user did NOT explicitly ask for. Refer only to 'the existing subject', 'the existing "
            "structures', or 'the existing scene' in their exact original colors and shapes.\n"
            "4. NO META-VERBS: Describe only the final visible filmed scene directly on camera (never write 'replaces', "
            "'adds', 'removes', 'transforms', 'edits', or 'captures')."
        )
    mode_hint = {
        "masked_region": (
            "Targeted replacement inside the guide mask (replace ONLY the requested subject while keeping all surrounding plate buildings/sky identical)"
            if intent == "replace"
            else "Additive localized VFX applied onto the exact unchanged original subject (keep exact original building design, colors, windows & silhouette 100% intact while the requested FX erupts at full intensity)"
        ),
        "background_replace": "Foreground subject preserved intact in front of the new background environment",
        "global_v2v": (
            "Whole-frame video-to-video transformation into the requested look while matching camera perspective"
            if intent == "replace"
            else "Whole-frame additive VFX/weather/lighting keeping every exact original building, color, subject, and camera layout locked in place"
        ),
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
        full_synth_in_mask = bool(payload.get("full_synth_in_mask", False))
        req_intent = payload.get("edit_intent")
        edit_intent = (
            req_intent if req_intent in ("preserve", "replace")
            else detect_edit_intent(raw_prompt, fx_mode, full_synth_in_mask)
        )
        raw_enh_dir = str(payload.get("enhancer_dir", "")).strip()
        enhancer_dir = Path(raw_enh_dir) if raw_enh_dir else None

        if not raw_prompt:
            raise ValueError("Empty raw_prompt")

        enhanced = None
        used_llm = False
        if enhancer_dir is not None and enhancer_dir.is_dir():
            enhanced = enhance_with_qwen(raw_prompt, fx_mode, telemetry, enhancer_dir, edit_intent=edit_intent)
            used_llm = enhanced is not None

        if not enhanced:
            enhanced = deterministic_expand(raw_prompt, fx_mode, telemetry, edit_intent=edit_intent)

        sys.stdout.write(
            json.dumps(
                {"ok": True, "enhanced_prompt": enhanced, "used_llm": used_llm, "edit_intent": edit_intent},
                ensure_ascii=False,
            ) + "\n"
        )
        sys.stdout.flush()
        return 0
    except Exception as exc:
        sys.stdout.write(json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False) + "\n")
        sys.stdout.flush()
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
