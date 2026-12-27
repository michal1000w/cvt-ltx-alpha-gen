"""OpenEXR writer/reader for LTX-SDR-2-HDR with exact binary chromaticities & SMPTE ST 2065-4 compliance.

- Writes the standard 32-byte binary OpenEXR `chromaticities` attribute (8x IEEE float32:
  redX, redY, greenX, greenY, blueX, blueY, whiteX, whiteY).
- For ACES2065-1 (AP0), enforces strict SMPTE ST 2065-4 ACES Container compliance:
  UNCOMPRESSED scanlines (compression=0) + `acesImageContainerFlag` (int=1) + AP0 chromaticities.
- Sanitizes NaN -> 0 and clamps [-65504, 65504] before FP16 conversion so DaVinci Resolve / Fusion
  never encounter Inf/NaN poisoning.
"""

from __future__ import annotations

import os
import struct
import zlib

import numpy as np

MAGIC = 0x01312F76
VERSION = 2
PIXEL_HALF = 1
CHANNELS = (("B", 2), ("G", 1), ("R", 0))
WITH_ALPHA = (("A", 3),) + CHANNELS
COMPRESSION_NONE = 0
COMPRESSION_ZIP = 3
ZIP_LINES = 16

# CIE 1931 xy chromaticities (rx, ry, gx, gy, bx, by, wx, wy)
CHROMATICITIES: dict[str, tuple[float, ...]] = {
    "acescg": (0.713, 0.293, 0.165, 0.830, 0.128, 0.044, 0.32168, 0.33767),
    "acescct": (0.713, 0.293, 0.165, 0.830, 0.128, 0.044, 0.32168, 0.33767),
    "aces2065_1": (0.73470, 0.26530, 0.00000, 1.00000, 0.00010, -0.07700, 0.32168, 0.33767),
    "rec709_linear": (0.6400, 0.3300, 0.3000, 0.6000, 0.1500, 0.0600, 0.3127, 0.3290),
    "srgb_linear": (0.6400, 0.3300, 0.3000, 0.6000, 0.1500, 0.0600, 0.3127, 0.3290),
    "rec2020_pq": (0.7080, 0.2920, 0.1700, 0.7970, 0.1310, 0.0460, 0.3127, 0.3290),
    "rec2020_hlg": (0.7080, 0.2920, 0.1700, 0.7970, 0.1310, 0.0460, 0.3127, 0.3290),
}


def _attribute(name: str, kind: str, data: bytes) -> bytes:
    return name.encode("ascii") + b"\0" + kind.encode("ascii") + b"\0" + struct.pack("<i", len(data)) + data


def _header(
    width: int,
    height: int,
    metadata: dict[str, str],
    layout,
    colorspace: str,
    compression: int,
) -> bytes:
    channels = b"".join(name.encode("ascii") + b"\0" + struct.pack("<iB3xii", PIXEL_HALF, 0, 1, 1) for name, _ in layout)
    window = struct.pack("<iiii", 0, 0, width - 1, height - 1)
    parts = [
        _attribute("channels", "chlist", channels + b"\0"),
        _attribute("compression", "compression", bytes([compression])),
        _attribute("dataWindow", "box2i", window),
        _attribute("displayWindow", "box2i", window),
        _attribute("lineOrder", "lineOrder", b"\0"),
        _attribute("pixelAspectRatio", "float", struct.pack("<f", 1.0)),
        _attribute("screenWindowCenter", "v2f", struct.pack("<ff", 0.0, 0.0)),
        _attribute("screenWindowWidth", "float", struct.pack("<f", 1.0)),
    ]
    cs_norm = colorspace.lower().replace("-", "_")
    if cs_norm in CHROMATICITIES:
        parts.append(_attribute("chromaticities", "chromaticities", struct.pack("<8f", *CHROMATICITIES[cs_norm])))
    if cs_norm == "aces2065_1":
        parts.append(_attribute("acesImageContainerFlag", "int", struct.pack("<i", 1)))
    for key, value in sorted(metadata.items()):
        parts.append(_attribute(key, "string", value.encode("utf-8")))
    return b"".join(parts) + b"\0"


def _pack_zip(raw: bytes) -> bytes:
    data = np.frombuffer(raw, dtype=np.uint8)
    half = (data.size + 1) // 2
    split = np.empty_like(data)
    split[:half], split[half:] = data[::2], data[1::2]
    predicted = split.copy()
    predicted[1:] = (split[1:].astype(np.int16) - split[:-1].astype(np.int16) + 128 + 256).astype(np.uint8)
    packed = zlib.compress(predicted.tobytes(), 6)
    return packed if len(packed) < len(raw) else raw


def _unpack_zip(packed: bytes, raw_size: int) -> bytes:
    if len(packed) == raw_size:
        return packed
    predicted = np.frombuffer(zlib.decompress(packed), dtype=np.uint8)
    if predicted.size != raw_size:
        raise ValueError("EXR block has unexpected decompressed size")
    split = (np.cumsum(predicted.astype(np.int64) - 128) + 128).astype(np.uint8) if predicted.size else predicted
    half = (raw_size + 1) // 2
    data = np.empty_like(split)
    data[::2], data[1::2] = split[:half], split[half:]
    return data.tobytes()


def write_exr_hdr(
    path: str,
    rgb: np.ndarray,
    colorspace: str = "acescg",
    metadata: dict[str, str] | None = None,
    alpha: np.ndarray | None = None,
) -> None:
    """Atomically write an HDR OpenEXR file with exact binary chromaticities and 0644 permissions."""
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError(f"Expected (H, W, 3), got {rgb.shape}")
    height, width, _ = rgb.shape
    clean_rgb = np.clip(np.nan_to_num(np.asarray(rgb, dtype=np.float32), nan=0.0, posinf=65504.0, neginf=-65504.0),
                        -65504.0, 65504.0)
    if alpha is not None:
        clean_a = np.clip(np.nan_to_num(np.asarray(alpha, dtype=np.float32), nan=1.0, posinf=1.0, neginf=0.0),
                          0.0, 1.0)
        pixels = np.dstack([clean_rgb, clean_a])
        layout = WITH_ALPHA
    else:
        pixels = clean_rgb
        layout = CHANNELS

    cs_norm = colorspace.lower().replace("-", "_")
    # Strict SMPTE ST 2065-4 ACES container compliance: uncompressed scanlines for ACES2065-1
    compression = COMPRESSION_NONE if cs_norm == "aces2065_1" else COMPRESSION_ZIP
    lines_per_block = 1 if compression == COMPRESSION_NONE else ZIP_LINES

    half = np.ascontiguousarray(pixels, dtype="<f2")
    meta = dict(metadata or {})
    meta.setdefault("software", "LTX-SDR-2-HDR")
    meta.setdefault("colorspace", cs_norm)
    header = struct.pack("<ii", MAGIC, VERSION) + _header(width, height, meta, layout, cs_norm, compression)

    blocks: list[tuple[int, bytes]] = []
    for y in range(0, height, lines_per_block):
        lines = half[y:y + lines_per_block]
        raw = b"".join(lines[i, :, c].tobytes() for i in range(lines.shape[0]) for _, c in layout)
        packed = raw if compression == COMPRESSION_NONE else _pack_zip(raw)
        blocks.append((y, packed))

    position = len(header) + 8 * len(blocks)
    offsets: list[int] = []
    for _, packed in blocks:
        offsets.append(position)
        position += 8 + len(packed)

    tmp = f"{path}.tmp{os.getpid()}"
    try:
        with open(tmp, "wb") as f:
            f.write(header)
            f.write(struct.pack(f"<{len(offsets)}Q", *offsets))
            for y, packed in blocks:
                f.write(struct.pack("<ii", y, len(packed)))
                f.write(packed)
        os.chmod(tmp, 0o644)
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def read_exr_hdr(
    path: str,
) -> tuple[np.ndarray, np.ndarray | None, dict[str, str], tuple[float, ...] | None, int]:
    """Read back an EXR written by write_exr_hdr: (rgb, alpha, string_meta, chromaticities, compression)."""
    with open(path, "rb") as f:
        data = f.read()
    magic, version = struct.unpack_from("<ii", data, 0)
    if magic != MAGIC or (version & 0xFF) != VERSION:
        raise ValueError(f"Unsupported EXR file: {path}")
    pos, width, height, compression = 8, 0, 0, -1
    metadata: dict[str, str] = {}
    chrom: tuple[float, ...] | None = None
    layout = CHANNELS
    while data[pos] != 0:
        end = data.index(b"\0", pos)
        name = data[pos:end].decode("ascii")
        pos = end + 1
        end = data.index(b"\0", pos)
        kind = data[pos:end].decode("ascii")
        pos = end + 1
        size = struct.unpack_from("<i", data, pos)[0]
        pos += 4
        if name == "dataWindow":
            x0, y0, x1, y1 = struct.unpack_from("<iiii", data, pos)
            width, height = x1 - x0 + 1, y1 - y0 + 1
        elif name == "compression":
            compression = data[pos]
        elif name == "channels":
            layout = WITH_ALPHA if data[pos:pos + 2] == b"A\0" else CHANNELS
        elif name == "chromaticities" and kind == "chromaticities" and size == 32:
            chrom = struct.unpack_from("<8f", data, pos)
        elif kind == "string":
            metadata[name] = data[pos:pos + size].decode("utf-8")
        elif kind == "int" and size == 4:
            metadata[name] = str(struct.unpack_from("<i", data, pos)[0])
        pos += size
    pos += 1
    if compression not in (COMPRESSION_NONE, COMPRESSION_ZIP):
        raise ValueError(f"Unsupported EXR compression {compression} in {path}")
    lines_per_block = ZIP_LINES if compression == COMPRESSION_ZIP else 1
    count = (height + lines_per_block - 1) // lines_per_block
    offsets = np.frombuffer(data, dtype="<u8", count=count, offset=pos)
    out = np.empty((height, width, len(layout)), dtype=np.float32)
    row_bytes = width * 2
    for at in offsets:
        y, size = struct.unpack_from("<ii", data, int(at))
        lines = min(lines_per_block, height - y)
        raw_size = lines * row_bytes * len(layout)
        chunk = data[int(at) + 8:int(at) + 8 + size]
        raw = chunk if compression == COMPRESSION_NONE else _unpack_zip(chunk, raw_size)
        values = np.frombuffer(raw, dtype="<f2")
        for line in range(lines):
            for i, (_, c) in enumerate(layout):
                start = (line * len(layout) + i) * width
                out[y + line, :, c] = values[start:start + width]
    return out[..., :3], (out[..., 3] if len(layout) == 4 else None), metadata, chrom, compression
