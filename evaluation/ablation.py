"""Ablation study: how much each part of LabGuard reduces false alarms.

    python evaluation/ablation.py                       # data/clips + data/clips/ground_truth.csv
    python evaluation/ablation.py --modes A C D --tol 2

    A  frame-by-frame detection (alert on every positive frame)
    B  + tracking (a track's positive frames merged into one event)
    C  + temporal reasoning (K-of-N confirmation, hysteresis, cooldown, occlusion grace)
    D  + context rules (session mode, schedule, hazard-zone requirements)  = full LabGuard

The YOLO models run once per clip (cached in data/eval_cache); every variant replays the same
detections, so differences come only from the reasoning layer. Per-clip context
(practical-session mode, after-hours) comes from the clip's sidecar JSON written by
tools/record_clips.py. Results go to outputs/eval/.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from evaluation.cache import ClipCache, ReplayItems, ReplayPersons, load_or_build  # noqa: E402
from evaluation.event_eval import Counts, GTEvent, PredEvent, load_ground_truth, match, summarize  # noqa: E402
from labguard.config import AppConfig, load_config  # noqa: E402
from labguard.pipeline import ABLATION_MODES, LabGuardPipeline  # noqa: E402
from labguard.zones import ZoneManager  # noqa: E402

log = logging.getLogger("ablation")
VIDEO_EXT = {".mp4", ".avi", ".mov", ".mkv", ".webm"}


def replay(cache: ClipCache, cfg: AppConfig, mode: str, context: dict, zones: ZoneManager) -> list[PredEvent]:
    persons, items = ReplayPersons(), ReplayItems(cache.classes)
    pl = LabGuardPipeline(cfg, persons, [items], zones=zones, mode=mode)
    pl.practical_session = bool(context.get("practical_session", True))
    pl.after_hours_mode = "on" if context.get("after_hours") else "off"
    if cache.width and cache.height:
        pl.zones.set_frame_size(cache.width, cache.height)
    last = 0.0
    for ts, cached_persons, dets in cache.frames:
        pl.process_observations([p.fresh() for p in cached_persons], list(dets), ts)
        last = ts
    pl.shutdown(last)
    return [PredEvent(cache.clip, ev.rule_id, ev.start_ts, ev.confirm_ts,
                      ev.end_ts if ev.end_ts is not None else last) for ev in pl.engine.history]


def run(clips: list[Path], gts: list[GTEvent], cfg: AppConfig, modes: list[str], tol: float,
        caches: dict[str, ClipCache] | None = None,
        ) -> tuple[dict[str, tuple[dict[str, Counts], dict[str, float]]], dict[str, ClipCache]]:
    models: list = []

    def factory():
        if not models:
            from labguard.pipeline import build_pipeline

            pl = build_pipeline(cfg)
            models.append((pl.person_source, pl.item_sources))
        return models[0]

    caches = dict(caches or {})
    contexts: dict[str, dict] = {}
    for clip in clips:
        if clip.name not in caches:
            log.info("Detections for %s (cached after the first run)", clip.name)
            caches[clip.name] = load_or_build(clip, cfg, factory)
        side = clip.with_suffix(".json")
        contexts[clip.name] = json.loads(side.read_text(encoding="utf-8")) if side.exists() else {}

    hours = sum(c.duration_s for c in caches.values()) / 3600
    results = {}
    for mode in modes:
        preds: list[PredEvent] = []
        for name, cache in caches.items():
            ctx = contexts.get(name, {})
            zfile = ctx.get("zones_file")
            zones = ZoneManager.from_file(cfg.root / zfile if zfile else cfg.path("zones_file"))
            preds += replay(cache, cfg, mode, ctx, zones)
        per_rule = match(preds, [g for g in gts if g.clip in caches], tol)
        results[mode] = (per_rule, summarize(per_rule, hours))
    return results, caches


def write_report(results, out: Path, hours: float, n_clips: int, unavailable: set[str]) -> None:
    out.mkdir(parents=True, exist_ok=True)
    cols = ["tp", "fp", "duplicates", "fn", "precision", "recall", "f1", "false_alarms_per_hour",
            "latency_mean_s", "latency_median_s"]
    with open(out / "ablation.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["mode", "description", *cols])
        for m, (_, s) in results.items():
            w.writerow([m, ABLATION_MODES[m], *[round(s[c], 4) if isinstance(s[c], float) else s[c] for c in cols]])
    with open(out / "ablation_per_rule.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["mode", "rule_id", "tp", "fp", "duplicates", "fn", "precision", "recall", "f1"])
        for m, (per_rule, _) in results.items():
            for rid, c in sorted(per_rule.items()):
                w.writerow([m, rid, c.tp, c.fp, c.duplicates, c.fn, round(c.precision, 4), round(c.recall, 4),
                            round(c.f1, 4)])

    base = results.get("A", (None, None))[1]
    lines = ["# LabGuard ablation study", "",
             f"{n_clips} clips, {hours * 60:.1f} min of video. Same cached detections for every variant.", "",
             "| Variant | Precision | Recall | F1 | False alarms / h | Duplicates | Mean latency (s) |",
             "|---|---|---|---|---|---|---|"]
    for m, (_, s) in results.items():
        lines.append(f"| **{m}** {ABLATION_MODES[m]} | {s['precision']:.3f} | {s['recall']:.3f} | {s['f1']:.3f} | "
                     f"{s['false_alarms_per_hour']:.1f} | {s['duplicates']} | {s['latency_mean_s']:.2f} |")
    if base and "D" in results and base["false_alarms_per_hour"] > 0:
        red = 100 * (1 - results["D"][1]["false_alarms_per_hour"] / base["false_alarms_per_hour"])
        lines += ["", f"False alarms per hour reduced by **{red:.1f} %** from A (frame-by-frame) to D (full LabGuard)."]
    if unavailable:
        lines += ["", "Rules in the ground truth with no detector loaded (counted as misses): "
                  + ", ".join(sorted(unavailable))]
    (out / "ablation.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    modes = list(results)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].bar(modes, [results[m][1]["f1"] for m in modes], color="#3a6ea5")
    axes[0].set_title("Event-level F1")
    axes[0].set_ylim(0, 1)
    axes[1].bar(modes, [results[m][1]["false_alarms_per_hour"] for m in modes], color="#d62828")
    axes[1].set_title("False alarms per hour")
    for a in axes:
        a.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Ablation: A frame-by-frame  B +tracking  C +temporal  D +context")
    fig.tight_layout()
    fig.savefig(out / "ablation.png", dpi=150)
    plt.close(fig)
    print("\n".join(lines))
    print(f"\nWritten to {out}")


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    ap = argparse.ArgumentParser()
    root = Path(__file__).resolve().parent.parent  # paths work from any working directory
    ap.add_argument("--clips", default=str(root / "data" / "clips"))
    ap.add_argument("--gt", default=None, help="default: <clips>/ground_truth.csv")
    ap.add_argument("--modes", nargs="+", default=list(ABLATION_MODES))
    ap.add_argument("--tol", type=float, default=2.0, help="seconds of slack when matching events")
    ap.add_argument("--config", default=None)
    ap.add_argument("--out", default=str(root / "outputs" / "eval"))
    args = ap.parse_args()

    cfg = load_config(args.config)
    clip_dir = Path(args.clips)
    how = ("Record clips first, e.g.:\n"
           "    python tools/record_clips.py --scenario goggles_removed\n"
           "(press r to start/stop, 1-9 to mark when violation V1-V9 starts and ends)")
    if not clip_dir.is_dir():
        sys.exit(f"No clip folder yet: {clip_dir}\n{how}")
    clips = sorted(p for p in clip_dir.iterdir() if p.suffix.lower() in VIDEO_EXT)
    if not clips:
        sys.exit(f"No video clips in {clip_dir}\n{how}")
    gt_path = Path(args.gt) if args.gt else clip_dir / "ground_truth.csv"
    if not gt_path.exists():
        sys.exit(f"No ground truth file {gt_path}.\nIt is written by tools/record_clips.py when you mark violations "
                 "with keys 1-9; clips with no violations at all still need it (record one violation clip).")
    gts = load_ground_truth(gt_path)
    results, caches = run(clips, gts, cfg, args.modes, args.tol)

    from labguard.reasoning.rules import build_rules

    classes = frozenset().union(*(c.classes for c in caches.values()))
    active = {r.rule_id for r in build_rules(cfg.rules, classes)}
    unavailable = {g.rule_id for g in gts} - active
    hours = sum(c.duration_s for c in caches.values()) / 3600
    write_report(results, Path(args.out), hours, len(clips), unavailable)


if __name__ == "__main__":
    main()
