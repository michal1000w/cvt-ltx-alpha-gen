"""Real MLX regression: guided RGB+A, frame holds and reuse of a fused transformer.

Run with the managed MLX Python. Models and prompt embeddings must be prepared.
Writes a JSON report, transport files and a preview under --out.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "worker"))
from ltxag_worker import colour, transport
from ltxag_worker.mlx_engine import Engine
from worker_smoke import make_frames


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--embeddings", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--rebuild-transformer", action="store_true", help="compare per-chunk reloads")
    ap.add_argument("--compare", help="require byte-identical mattes to this earlier run directory")
    a = ap.parse_args()
    out = Path(a.out).absolute()
    out.mkdir(parents=True, exist_ok=True)
    rgb, truth = make_frames(512, 512, 5)
    rgba = np.concatenate([rgb, truth[..., None]], axis=-1).astype("<f2")
    inp = out / "ltxag_guided_in.bin"
    with inp.open("wb") as f:
        f.write(transport.HEADER.pack(transport.IN_MAGIC, transport.VERSION, 512, 512, 5, 4))
        rgba.tofile(f)
    t0 = time.monotonic()
    events = []

    def emit(*parts):
        line = " ".join(map(str, parts))
        events.append({"seconds": round(time.monotonic() - t0, 3), "event": line})
        print(line, flush=True)

    engine = Engine(a.model_dir, a.embeddings, "mlx-q8", emit,
                    keep_transformer=not a.rebuild_transformer)
    prefix = str(out / "matte")
    engine.run(str(inp), [(0, 5), (0, 5)], prefix, colour.Converter("Bypass"), emit,
               seed=1234, holds=[2, 2])
    mattes = []
    for i in range(2):
        with open(f"{prefix}_{i}.bin", "rb") as f:
            header = transport.HEADER.unpack(f.read(transport.HEADER.size))
            assert header == (transport.OUT_MAGIC, 1, 512, 512, 5, 1), header
            mattes.append(np.fromfile(f, dtype="<f2").reshape(5, 512, 512).astype(np.float32))
    inside = float(mattes[0][truth > 0.99].mean())
    outside = float(mattes[0][truth < 0.01].mean())
    repeat_error = float(np.abs(mattes[0] - mattes[1]).max())
    report = {"backend": "mlx", "seconds": time.monotonic() - t0,
              "peak_gb": engine.mx.get_peak_memory() / 2**30,
              "inside_mean": inside, "outside_mean": outside,
              "repeat_max_error": repeat_error, "torch_imported": "torch" in sys.modules,
              "retained_models": not a.rebuild_transformer,
              "events": events}
    if a.compare:
        report["matches_baseline"] = all((out / f"matte_{i}.bin").read_bytes()
                                           == (Path(a.compare) / f"matte_{i}.bin").read_bytes()
                                           for i in range(2))
    report["passed"] = (inside > 0.8 and outside < 0.1 and repeat_error == 0
                        and not report["torch_imported"] and np.isfinite(mattes).all()
                        and report.get("matches_baseline", True))
    # numpy.bool_ is not JSON serializable.
    report["passed"] = bool(report["passed"])
    (out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    from PIL import Image
    preview = np.concatenate([rgb[2].astype(np.float32),
                              np.repeat(mattes[0][2, ..., None], 3, axis=-1)], axis=1)
    Image.fromarray((np.clip(preview, 0, 1) * 255).astype(np.uint8)).save(out / "preview.png")
    print(json.dumps({k: v for k, v in report.items() if k != "events"}), flush=True)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
