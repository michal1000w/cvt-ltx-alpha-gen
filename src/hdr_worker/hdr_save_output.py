"""Save HDR Output for LTX-SDR-2-HDR: writes half-float OpenEXR with binary chromaticities
(and uncompressed SMPTE ST 2065-4 for ACES2065-1) and adds a Fusion Loader node.

  python -I -B hdr_save_output.py <host> <node id> <token> <first> <last> <output folder> <staging folder> <colorspace>
  python -I -B hdr_save_output.py <host> <node id> --abort
"""

from __future__ import annotations

import os
import re
import shutil
import struct
import sys
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402

from ltxhdr_worker import exr_hdr, fusion_link  # noqa: E402

HEADER = struct.Struct("<4i")


def safe(text: str) -> str:
    return re.sub(r"_+", "_", re.sub(r"[^A-Za-z0-9_.]", "_", text)).strip("_.")


def next_take(folder: str, name: str) -> str:
    pattern = re.compile(re.escape(f"{name}_LTXHDR_v") + r"(\d+)(\.part)?$")
    try:
        found = [int(m.group(1)) for m in map(pattern.match, os.listdir(folder)) if m]
    except OSError:
        found = []
    return f"{name}_LTXHDR_v{max(found, default=0) + 1:03d}"


def frame_file(folder: str, frame: int, last: int) -> str:
    digits = max(4, len(str(last)))
    return os.path.join(folder, f"{os.path.basename(folder).removesuffix('.part')}.{frame:0{digits}d}.exr")


def staged_file(staging: str, frame: int) -> str:
    return os.path.join(staging, f"{frame}.raw")


def read_staged(path: str) -> tuple[tuple[int, int, int, int], np.ndarray]:
    with open(path, "rb") as f:
        area = HEADER.unpack(f.read(HEADER.size))
        data = np.fromfile(f, dtype="<f2")
    x1, y1, x2, y2 = area
    return area, data.reshape(y2 - y1, x2 - x1, 4)


def on_frame(area: tuple[int, int, int, int], pixels: np.ndarray, width: int, height: int) -> np.ndarray:
    x1, y1, x2, y2 = area
    if (x1, y1, x2, y2) == (0, 0, width, height):
        return pixels
    out = np.zeros((height, width, 4), np.float16)
    left, right, bottom, top = max(x1, 0), min(x2, width), max(y1, 0), min(y2, height)
    if left < right and bottom < top:
        out[height - top:height - bottom, left:right] = pixels[y2 - top:y2 - bottom, left - x1:right - x1]
    return out


def write_take(
    staging: str,
    folder: str,
    name: str,
    first: int,
    last: int,
    size: tuple[int, int],
    colorspace: str = "acescg",
) -> str:
    frames = range(first, last + 1)
    missing = [f for f in frames if not os.path.exists(staged_file(staging, f))]
    if missing:
        raise RuntimeError(
            f"only {len(frames) - len(missing)} of {len(frames)} frames were drawn (first missing: {missing[0]})"
        )
    areas = []
    for f in frames:
        with open(staged_file(staging, f), "rb") as fp:
            areas.append(HEADER.unpack(fp.read(HEADER.size)))
    width = max(size[0], *(a[2] for a in areas))
    height = max(size[1], *(a[3] for a in areas))
    os.makedirs(folder, exist_ok=True)
    target = os.path.join(folder, next_take(folder, name))
    part = target + ".part"
    os.mkdir(part)

    def one(frame: int) -> None:
        pixels = on_frame(*read_staged(staged_file(staging, frame)), width, height)
        exr_hdr.write_exr_hdr(
            frame_file(part, frame, last),
            pixels[..., :3],
            colorspace=colorspace,
            metadata={"software": "LTX-SDR-2-HDR"},
            alpha=pixels[..., 3],
        )
        os.unlink(staged_file(staging, frame))

    try:
        with ThreadPoolExecutor(min(8, os.cpu_count() or 4)) as pool:
            list(pool.map(one, frames))
        os.rename(part, target)
    except BaseException:
        shutil.rmtree(part, ignore_errors=True)
        raise
    return target


def save(
    host: str,
    node_id: str,
    token: str,
    first: int,
    last: int,
    folder: str,
    staging: str,
    colorspace: str = "acescg",
    link=fusion_link,
) -> tuple[bool, str]:
    try:
        where = link.locate(host, node_id, folder)
        lines, problem = link.render(host, node_id, token, first, last)
        problem = problem or next((line[8:] for line in lines if line.startswith("PROBLEM ")), "")
        if problem:
            return False, f"Not saved: {problem}."
        name = safe(where["comp_name"]) or "shot"
        try:
            take = write_take(staging, where["folder"], name, first, last, where["size"], colorspace)
        except (OSError, RuntimeError) as exc:
            return False, f"Not saved: {str(exc)[:200]}."
        done = f"Saved {os.path.basename(take)}: frames {first}-{last}."
        if not where["wanted"]:
            done += f" It went to {where['folder']} because {where['problem']}."
        why = link.add_loader(where, host, node_id, os.path.basename(take), frame_file(take, first, last), first, last - first + 1)
        return True, done + (f" The Loader was not added: {why}. The files are in {take}." if why else "")
    finally:
        if staging and os.path.basename(staging).startswith("ltxhdr_save_"):
            shutil.rmtree(staging, ignore_errors=True)


def main() -> int:
    host, node_id, token = sys.argv[1:4]
    if token == "--abort":
        fusion_link.abort(host, node_id)
        return 0
    first, last, folder, staging = int(sys.argv[4]), int(sys.argv[5]), sys.argv[6], sys.argv[7]
    colorspace = sys.argv[8] if len(sys.argv) > 8 else "acescg"
    try:
        good, text = save(host, node_id, token, first, last, folder, staging, colorspace)
    except Exception as exc:  # noqa: BLE001
        good, text = False, f"Not saved: {type(exc).__name__} {str(exc)[:160]}."
    print(f"LTXHDR {'DONE' if good else 'PROBLEM'} {text}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
