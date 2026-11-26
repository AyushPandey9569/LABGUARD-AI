"""System benchmark: end-to-end FPS, per-stage latency, GPU memory, CPU and RAM.

    python evaluation/benchmark_fps.py                         # webcam, GPU then CPU, 300 frames each
    python evaluation/benchmark_fps.py --source data/clips/x.mp4 --devices cuda:0 --frames 500

Writes outputs/eval/benchmark.md and benchmark.csv.
"""

from __future__ import annotations

import argparse
import copy
import csv
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from labguard.config import load_config  # noqa: E402
from labguard.ingestion import VideoSource  # noqa: E402
from labguard.pipeline import build_pipeline  # noqa: E402
from labguard.privacy.blur import blur_faces  # noqa: E402
from labguard.visualization.overlay import render  # noqa: E402


def bench(cfg, source: str, device: str, frames: int, warmup: int = 20) -> dict:
    import psutil
    import torch

    cfg = copy.deepcopy(cfg)
    cfg.raw["device"] = device
    pl = build_pipeline(cfg)
    labels = {r.rule_id: r.label for r in pl.rules}
    is_file = not source.isdigit()
    src = VideoSource("file" if is_file else "webcam", source if is_file else int(source),
                      cfg.get("source.width"), cfg.get("source.height"))
    proc = psutil.Process()
    proc.cpu_percent(None)
    if device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()
    stages: dict[str, list[float]] = {"pose_track": [], "detect": [], "reason": [], "draw": [], "total": []}
    n = 0
    t_start = None
    for pkt in src:
        t0 = time.perf_counter()
        r = pl.process(pkt.frame, pkt.ts)
        t1 = time.perf_counter()
        base = blur_faces(pkt.frame, r.persons) if cfg.get("privacy.blur_faces", False) else pkt.frame
        render(base, r, pl.zones, labels, 0.0, True)
        t2 = time.perf_counter()
        n += 1
        if n == warmup:
            t_start = time.perf_counter()
            proc.cpu_percent(None)
        if n > warmup:
            for k, v in r.timings_ms.items():
                stages[k].append(v)
            stages["draw"].append((t2 - t1) * 1000)
            stages["total"].append((t2 - t0) * 1000)
        if n >= frames + warmup:
            break
    src.stop()
    wall = time.perf_counter() - (t_start or time.perf_counter())
    measured = max(1, n - warmup)
    out = {
        "device": torch.cuda.get_device_name(0) if device.startswith("cuda") else "CPU",
        "frames": measured,
        "fps_end_to_end": measured / wall if wall > 0 else 0.0,
        "fps_compute_only": 1000 / statistics.fmean(stages["total"]) if stages["total"] else 0.0,
        "cpu_percent": proc.cpu_percent(None),
        "ram_mb": proc.memory_info().rss / 1e6,
        "gpu_mem_mb": torch.cuda.max_memory_allocated() / 1e6 if device.startswith("cuda") else 0.0,
    }
    for k, v in stages.items():
        out[f"{k}_ms"] = statistics.fmean(v) if v else 0.0
    return out


def main() -> None:
    cfg = load_config()
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default=str(cfg.get("source.uri", 1)))
    ap.add_argument("--devices", nargs="+", default=["cuda:0", "cpu"])
    ap.add_argument("--frames", type=int, default=300)
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent.parent / "outputs" / "eval"))
    args = ap.parse_args()

    rows = []
    for d in args.devices:
        print(f"Benchmarking on {d} ...")
        rows.append(bench(cfg, args.source, d, args.frames if d != "cpu" else min(args.frames, 100)))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "benchmark.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        for r in rows:
            w.writerow({k: round(v, 2) if isinstance(v, float) else v for k, v in r.items()})
    lines = ["# LabGuard system benchmark", "",
             f"Source: `{args.source}`, pose imgsz {cfg.get('models.pose.imgsz')}, objects imgsz "
             f"{cfg.get('models.objects.imgsz')}, PPE model: {cfg.get('models.ppe.weights') or 'none'}", "",
             "| Device | FPS (end-to-end) | FPS (compute) | Pose+track ms | Detect ms | Reasoning ms | Draw ms | "
             "CPU % | RAM MB | GPU MB |", "|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['device']} | {r['fps_end_to_end']:.1f} | {r['fps_compute_only']:.1f} | "
                     f"{r['pose_track_ms']:.1f} | {r['detect_ms']:.1f} | {r['reason_ms']:.2f} | {r['draw_ms']:.1f} | "
                     f"{r['cpu_percent']:.0f} | {r['ram_mb']:.0f} | {r['gpu_mem_mb']:.0f} |")
    lines += ["", "End-to-end FPS is capped by the camera (30 FPS for a webcam); compute FPS is what the "
              "processing alone could sustain."]
    (out / "benchmark.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
