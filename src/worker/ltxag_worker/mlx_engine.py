"""Native MLX Alpha Gen inference; no torch or MPS execution.

Uses the pinned xocialize LTX port and its mlx-community 2.5 pack format.
The OFX transport stays float16; encoding, joint audio/video denoising and the
diffusion decoder run on Metal through MLX. Audio is never decoded.
"""

from __future__ import annotations

import contextlib
import gc
import hashlib
import json
import os
from pathlib import Path
import threading
import time

import numpy as np

from . import padding, transport

RUNTIME_COMMIT = "8ebae0a7cb08312fbf884790b91b4d155e714cdc"
LORA_NAME = "ltx-2.5-22b-ic-lora-alpha-gen-0.9.safetensors"
SIGMAS = [1.0, 0.99375, 0.9875, 0.98125, 0.975, 0.909375, 0.725, 0.421875, 0.0]
REQUIRED_FILES = ("config.json", "embedded_config.json", "transformer-distilled.safetensors",
                  "vae_encoder.safetensors", "vae_diffusion_decoder.safetensors",
                  "connector.safetensors", "gemma4-12b-ltx-v1/config.json",
                  "gemma4-12b-ltx-v1/model.safetensors.index.json", "loras/" + LORA_NAME)


def validate_model_dir(model_dir: str) -> Path:
    root = Path(model_dir).expanduser().absolute()
    missing = [name for name in REQUIRED_FILES if not (root / name).is_file()]
    if missing:
        raise FileNotFoundError("Incomplete MLX model folder: " + ", ".join(missing)
                                + ". Run Setup with the MLX pack/cache as Existing Models.")
    config = json.loads((root / "config.json").read_text())
    if not str(config.get("model_version", "")).startswith("2.5"):
        raise ValueError("Alpha Gen requires the LTX-2.5 MLX model pack")
    index = json.loads((root / "gemma4-12b-ltx-v1/model.safetensors.index.json").read_text())
    for name in set(index["weight_map"].values()):
        if not (root / "gemma4-12b-ltx-v1" / name).is_file():
            raise FileNotFoundError("Missing MLX text encoder shard: " + name)
    return root


def embedding_identity(root: Path) -> str:
    """Invalidate cached embeddings when the text tower, connector or runtime changes."""
    paths = [root / "connector.safetensors", root / "embedded_config.json"]
    paths.extend(sorted((root / "gemma4-12b-ltx-v1").glob("*")))
    records = [(str(p.relative_to(root)), p.stat().st_size, p.stat().st_mtime_ns)
               for p in paths if p.is_file()]
    payload = json.dumps([RUNTIME_COMMIT, records], separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()


def build_embeddings(model_dir: str, path: str, emit=print):
    # Changing padding changes Gemma's positional encoding, even for an empty
    # prompt. Other applications' tuning variables must not change our recipe.
    os.environ["LTX2_GEMMA_MAX_LENGTH"] = "1024"
    import mlx.core as mx
    from ltx_pipelines_mlx.utils.blocks import PromptEncoder

    root = validate_model_dir(model_dir)
    source = embedding_identity(root)
    if os.path.isfile(path):
        values, metadata = mx.load(path, return_metadata=True)
        if metadata.get("source") == source and {"video_encoding", "audio_encoding"} <= values.keys():
            mx.eval(values)
            emit("info", "MLX empty-prompt cache reused")
            return values["video_encoding"], values["audio_encoding"]
    emit("info", "building empty-prompt embeddings with MLX (one-time Gemma 4 load)")
    encoder = PromptEncoder(root)
    try:
        video, audio = encoder("")
        mx.eval(video, audio)
        if not bool(mx.all(mx.isfinite(video))) or not bool(mx.all(mx.isfinite(audio))):
            raise RuntimeError("MLX text encoder produced non-finite embeddings")
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        tmp = path + f".{os.getpid()}.tmp.safetensors"
        try:
            mx.save_safetensors(tmp, {"video_encoding": video, "audio_encoding": audio},
                                metadata={"source": source, "backend": "mlx"})
            os.replace(tmp, path)
        finally:
            if os.path.exists(tmp):
                os.unlink(tmp)
        return video, audio
    finally:
        encoder.free()
        gc.collect()
        mx.clear_cache()


def prepare_frames(raw: np.ndarray, conv, hold: int):
    """Keep RGB, guide mask and held frames aligned through padding/cropping."""
    if raw.ndim != 4 or raw.shape[-1] not in (3, 4):
        raise ValueError("input must contain RGB or RGB plus a guide mask")
    if hold not in (1, 2, 4, 8):
        raise ValueError("frame hold must be 1, 2, 4 or 8")
    n, h, w = raw.shape[:3]
    guide = raw[..., 3].astype(np.float32) if raw.shape[-1] == 4 else None
    frames = np.clip(conv.apply(raw[..., :3]), 0.0, 1.0)
    if hold > 1:
        indices = padding.hold_indices(n, hold)
        frames = frames[indices]
        if guide is not None:
            guide = guide[indices]
    frames, (top, left) = padding.pad_spatial(frames)
    frames = padding.pad_temporal(frames)
    if len(frames) > 145:
        raise ValueError("Alpha Gen supports at most 145 model frames per chunk, including frame holds")
    if guide is not None:
        guide, _ = padding.pad_spatial(np.clip(guide[..., None], 0.0, 1.0))
        guide = padding.pad_temporal(guide)[..., 0]
    return frames, guide, (n, top, left, h, w)


def latent_guide_mask(guide: np.ndarray) -> np.ndarray:
    """Exact area downsampling: 32x32 spatial cells, causal 1+8n temporal cells."""
    f, h, w = guide.shape
    if h % 32 or w % 32 or (f - 1) % 8:
        raise ValueError("guide mask must be padded to /32 spatially and 8n+1 frames")
    spatial = guide.reshape(f, h // 32, 32, w // 32, 32).mean(axis=(2, 4))
    if f > 1:
        spatial = np.concatenate([spatial[:1], spatial[1:].reshape(-1, 8, h // 32, w // 32).mean(axis=1)])
    return spatial.reshape(1, -1).astype(np.float32)


@contextlib.contextmanager
def step_progress(callback):
    """Scope the pinned sampler's progress adapter to this single-threaded worker."""
    from ltx_pipelines_mlx.utils import samplers

    original = samplers.tqdm

    def stepping(items, *args, **kwargs):
        for i, item in enumerate(items):
            yield item
            callback(i + 1, len(items))

    samplers.tqdm = stepping
    try:
        yield
    finally:
        samplers.tqdm = original


class Engine:
    def __init__(self, model_dir: str, embeddings: str, precision: str, emit,
                 keep_transformer: bool = True, frames_on_gpu: bool = False):
        if precision != "mlx-q8":
            raise ValueError("The MLX backend uses the prequantized 8-bit pack; select mlx-q8")
        self.root = validate_model_dir(model_dir)
        os.environ["LTX2_COMPUTE_DTYPE"] = "bfloat16"
        os.environ.pop("LTX2_DIT_FP32", None)
        os.environ["LTX2_NA_IMPL"] = "box"  # fused, window-masked Metal attention
        import mlx.core as mx
        from ltx_pipelines_mlx.ic_lora import ICLoraPipeline

        if not mx.metal.is_available():
            raise RuntimeError("No Apple Metal GPU is available to MLX")
        self.mx = mx
        self.keep_transformer = keep_transformer
        self.video_embeds, self.audio_embeds = build_embeddings(str(self.root), embeddings, emit)
        self.pipeline = ICLoraPipeline(str(self.root),
                                       lora_paths=[(str(self.root / "loras" / LORA_NAME), 1.0)])
        self.pipeline.verbose = False
        self.working_set = mx.device_info()["max_recommended_working_set_size"]
        # Bound the allocator's reusable heap; retaining tens of GB after a
        # layer has finished defeats the benefit of quantized weights.
        mx.set_cache_limit(min(2 * 1024**3, self.working_set // 16))
        emit("info", f"MLX {mx.__version__}, {mx.device_info()['device_name']}; distilled q8 + Alpha Gen, "
                     "8 steps, joint audio/video denoising, diffusion VAE")

    def vram_gb(self) -> float:
        return (self.mx.get_active_memory() + self.mx.get_cache_memory()) / 2**30

    def drop_transformer(self) -> None:
        self.pipeline.dit = None
        self.pipeline.image_conditioner.free()
        gc.collect()
        self.mx.clear_cache()

    def _load_transformer(self, emit):
        if self.pipeline.dit is None:
            t0 = time.monotonic()
            self.pipeline.dit = self.pipeline._load_transformer_with_optional_streaming(
                self.root / "transformer-distilled.safetensors")
            # Exactly once per load: applying a fused adapter again on the next
            # chunk would compound its delta and corrupt subsequent mattes.
            self.pipeline._fuse_loras()
            import mlx.nn as nn
            quantized = [m for _, m in self.pipeline.dit.named_modules() if isinstance(m, nn.QuantizedLinear)]
            if not quantized or any(m.bits != 8 for m in quantized):
                self.drop_transformer()
                raise ValueError("Expected the pinned MLX 8-bit distilled transformer; run Setup again")
            self.mx.eval(self.pipeline.dit.parameters())
            self.mx.clear_cache()
            emit("info", f"MLX transformer and Alpha Gen LoRA loaded in {time.monotonic() - t0:.1f} s; "
                         f"{len(quantized)} quantized 8-bit linear layers")

    def _generate(self, frames, guide, seed, on_step, emit):
        mx = self.mx
        from ltx_core_mlx.conditioning.types.reference_video_cond import VideoConditionByReferenceLatent
        from ltx_core_mlx.conditioning.types.attention_strength_wrapper import ConditioningItemAttentionStrengthWrapper
        from ltx_core_mlx.model.transformer.model import X0Model
        from ltx_core_mlx.utils.positions import compute_video_positions, compute_audio_positions, compute_audio_token_count
        from ltx_pipelines_mlx.utils.helpers import create_noised_state
        from ltx_pipelines_mlx.utils.samplers import denoise_loop

        n, h, w = frames.shape[:3]
        f, lh, lw = 1 + (n - 1) // 8, h // 32, w // 32
        t_encode = time.monotonic()
        encoder = self.pipeline.image_conditioner.load()
        # The reference encoder can overflow in fp16; keep its convolution
        # arithmetic in fp32, as in the existing matte recipe.
        encoder.set_dtype(mx.float32)
        video = mx.array(np.ascontiguousarray(frames.transpose(3, 0, 1, 2)[None]), dtype=mx.float32)
        reference = encoder.encode(video * 2.0 - 1.0).astype(mx.bfloat16)
        mx.eval(reference)
        del video, encoder
        self.pipeline.image_conditioner.free()
        emit("info", f"MLX reference encode: {time.monotonic() - t_encode:.2f} s, "
                     f"cumulative peak {mx.get_peak_memory() / 2**30:.2f} GB")
        if tuple(reference.shape) != (1, 128, f, lh, lw):
            raise RuntimeError(f"Unexpected reference latent shape: {reference.shape}")
        if not bool(mx.all(mx.isfinite(reference))):
            raise RuntimeError("MLX VAE encoder produced non-finite values")
        positions = compute_video_positions(f, lh, lw, frame_rate=24.0)
        ref_tokens = reference.transpose(0, 2, 3, 4, 1).reshape(1, -1, 128)
        condition = VideoConditionByReferenceLatent(reference_latent=ref_tokens,
                    reference_positions=positions, downscale_factor=1, strength=1.0)
        if guide is not None:
            condition = ConditioningItemAttentionStrengthWrapper(
                conditioning=condition, attention_mask=mx.array(latent_guide_mask(guide)))
        count = f * lh * lw
        video_state = create_noised_state(base_shape=(1, count, 128), conditionings=[condition],
                      spatial_dims=(f, lh, lw), positions=positions, seed=seed, sigma=1.0, initial_latent=None)
        audio_count = compute_audio_token_count(n, frame_rate=24.0)
        audio_state = create_noised_state(base_shape=(1, audio_count, 128), conditionings=[],
                      spatial_dims=(f, lh, lw), positions=compute_audio_positions(audio_count),
                      seed=seed + 1, sigma=1.0, initial_latent=None)
        # LTX 2.5 always marks the target's first latent frame as a keyframe.
        # Appended reference tokens have identical positions but are not targets.
        keyframes = mx.concatenate([mx.ones((1, lh * lw, 1)),
                                   mx.zeros((1, video_state.latent.shape[1] - lh * lw, 1))], axis=1)
        self._load_transformer(emit)
        t_denoise = time.monotonic()
        with step_progress(on_step):
            result = denoise_loop(model=X0Model(self.pipeline.dit), video_state=video_state,
                     audio_state=audio_state, video_text_embeds=self.video_embeds,
                     audio_text_embeds=self.audio_embeds, sigmas=SIGMAS, keyframes_mask=keyframes,
                     show_progress=False)
        latent = self.pipeline.video_patchifier.unpatchify(result.video_latent[:, :count], (f, lh, lw))
        mx.eval(latent)
        emit("info", f"MLX eight-step denoise: {time.monotonic() - t_denoise:.2f} s, "
                     f"cumulative peak {mx.get_peak_memory() / 2**30:.2f} GB")
        del result, video_state, audio_state, reference, ref_tokens, condition
        if not self.keep_transformer:
            self.drop_transformer()
        return latent

    def _decode(self, latent, seed, emit):
        mx = self.mx
        from ltx_core_mlx.model.video_vae.diffusion_video_decoder import DiffusionVideoDecoder
        from ltx_core_mlx.utils.weights import load_split_safetensors

        t_decode = time.monotonic()
        decoder = DiffusionVideoDecoder()
        weights = load_split_safetensors(self.root / "vae_diffusion_decoder.safetensors",
                                        prefix="vae_diffusion_decoder.")
        decoder.load_weights([(k, v.astype(mx.float32)) for k, v in weights.items()], strict=True)
        del weights
        # Decode pixels directly: no ffmpeg, 8-bit conversion or dropped first
        # frame. Alpha transport must preserve soft edges and exact alignment.
        pixels = decoder.decode_to_rgb(latent, key=mx.random.key(seed + 2), tile=(1, 8))
        matte = mx.mean(pixels, axis=1)[0]
        mx.eval(matte)
        result = np.array(matte, dtype=np.float32)
        del pixels, matte, decoder
        gc.collect()
        mx.clear_cache()
        emit("info", f"MLX diffusion decode: {time.monotonic() - t_decode:.2f} s")
        return result

    def run(self, inp, chunks, out_prefix, conv, emit, seed=1234, holds=None):
        if not os.path.basename(inp).startswith("ltxag_"):
            raise ValueError("input must be a staged ltxag_* file")
        holds = holds or [1] * len(chunks)
        if len(holds) != len(chunks):
            raise ValueError("one frame hold is required per chunk")
        mx = self.mx
        emit("info", conv.describe())
        reserved_start = self.vram_gb()
        mx.reset_peak_memory()
        peak_reserved = [reserved_start]
        stop_sampling = threading.Event()

        def sample_memory():
            while not stop_sampling.wait(0.25):
                peak_reserved[0] = max(peak_reserved[0], self.vram_gb())

        sampler = threading.Thread(target=sample_memory, daemon=True)
        sampler.start()
        try:
            for i, (start, length) in enumerate(chunks):
                t0 = time.monotonic()
                emit("stage", i, "converting" if conv.active else "preparing")
                raw = transport.read_frames_range(inp, start, length)
                fingerprint = hashlib.sha1(np.ascontiguousarray(raw[..., :3]).tobytes()).hexdigest()[:12]
                emit("info", f"input {fingerprint}; frames from {start}, {length} frames")
                frames, guide, crop = prepare_frames(raw, conv, int(holds[i]))
                del raw
                emit("info", f"chunk {i + 1}/{len(chunks)}: MLX {frames.shape[0]}x{frames.shape[2]}x{frames.shape[1]}"
                             + (" guided by input alpha" if guide is not None else ""))
                emit("stage", i, "denoising")

                def on_step(k, steps):
                    emit("step", i, k, steps)

                latent = self._generate(frames, guide, seed, on_step, emit)
                del frames, guide
                emit("stage", i, "decoding")
                matte = self._decode(latent, seed, emit)
                del latent
                n, top, left, h, w = crop
                if not np.isfinite(matte).all():
                    raise RuntimeError("MLX decoder produced non-finite matte values")
                if matte.shape[1:] != ((h + 31) // 32 * 32, (w + 31) // 32 * 32):
                    raise RuntimeError(f"MLX decoded unexpected spatial dimensions: {matte.shape}")
                if holds[i] > 1:
                    matte = matte[padding.held_output_indices(n, holds[i])]
                matte = padding.crop(np.clip(matte, 0.0, 1.0), n, top, left, h, w)
                transport.write_mattes(f"{out_prefix}_{i}.bin", matte)
                emit("info", f"chunk {i + 1}: {time.monotonic() - t0:.1f} s, "
                             f"MLX peak {mx.get_peak_memory() / 2**30:.2f} GB")
                emit("chunk_done", i)
        finally:
            stop_sampling.set()
            sampler.join()
            peak = mx.get_peak_memory() / 2**30
            reserved = max(peak, peak_reserved[0], self.vram_gb())
            emit("vram", f"{max(0.0, self.working_set / 2**30 - reserved):.2f}", f"{peak:.2f}",
                 f"{reserved:.2f}", f"{reserved_start:.2f}", f"mlx-{mx.__version__}")
