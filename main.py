"""LabGuard AI - live monitoring entry point.

Examples:
    python main.py                               # webcam from configs/default.yaml
    python main.py --source 1                    # second webcam
    python main.py --source lab_clip.mp4 --save outputs/annotated.mp4
    python main.py --frame-by-frame              # ablation baseline (no temporal reasoning)

Keys:  q quit  |  p toggle practical-session mode  |  z toggle zones  |  k toggle skeleton
"""

from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path

import cv2

from labguard.cameras import apply_camera, get_camera
from labguard.config import load_config
from labguard.incidents import IncidentManager
from labguard.ingestion import VideoSource
from labguard.pipeline import build_pipeline
from labguard.privacy.blur import blur_faces
from labguard.reasoning.temporal import EngineEventKind
from labguard.streaming import MJPEGServer
from labguard.types import SCENE_TRACK_ID
from labguard.visualization.overlay import render

log = logging.getLogger("labguard")


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="LabGuard AI live monitor")
    ap.add_argument("--config", default=None, help="path to config YAML (default: configs/default.yaml)")
    ap.add_argument("--camera", default=None, help="camera id from the cameras list (default: the first camera)")
    ap.add_argument("--source", default=None, help="override the camera source: webcam index, video file, rtsp:// URL")
    ap.add_argument("--save", default=None, help="write the annotated video to this path")
    ap.add_argument("--no-show", action="store_true", help="do not open a window")
    ap.add_argument("--max-frames", type=int, default=0, help="stop after N processed frames")
    ap.add_argument("--frame-by-frame", action="store_true", help="disable temporal reasoning (baseline)")
    ap.add_argument("--no-record", action="store_true", help="do not write events/evidence to the database")
    return ap.parse_args()


def source_from_args(arg: str | None, cfg) -> tuple[str, str | int]:
    if arg is None:
        return str(cfg.get("source.type", "webcam")), cfg.get("source.uri", 0)
    if arg.isdigit():
        return "webcam", int(arg)
    if arg.lower().startswith(("rtsp://", "http://", "https://")):
        return "rtsp", arg
    return "file", arg


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
                        datefmt="%H:%M:%S")
    args = parse_args()
    base_cfg = load_config(args.config)
    camera = get_camera(base_cfg, args.camera)
    cfg = apply_camera(base_cfg, camera)
    log.info("Camera %s (%s): %s", camera.id, camera.name, camera.source)
    src_type, uri = source_from_args(args.source, cfg)

    pipeline = build_pipeline(cfg, frame_by_frame=args.frame_by_frame)
    labels = {r.rule_id: r.label for r in pipeline.rules}
    source = VideoSource(
        src_type, uri,
        width=cfg.get("source.width"), height=cfg.get("source.height"),
        process_every_n=int(cfg.get("source.process_every_n_frames", 1)),
        reconnect_s=float(cfg.get("source.reconnect_seconds", 5)),
    )

    incidents = None if args.no_record else IncidentManager(
        cfg, pipeline, f"{camera.name} ({src_type}:{uri})",
        ts_offset=time.time() if src_type == "file" else 0.0,  # file time -> wall clock
        frame_by_frame=args.frame_by_frame,
    )
    stream = None
    if cfg.get("streaming.enabled", True):
        stream = MJPEGServer(port=int(cfg.get("streaming.port", 8765)), quality=int(cfg.get("streaming.quality", 75)))
        if not stream.start():
            stream = None
    if incidents is not None and stream is not None:
        incidents.stream_url = stream.url
    blur = bool(cfg.get("privacy.blur_faces", True))
    blur_method = str(cfg.get("privacy.blur_method", "gaussian"))

    writer: cv2.VideoWriter | None = None
    show_zones, show_skel = True, True
    fps, last = 0.0, time.perf_counter()
    processed = 0
    ts = 0.0
    # The LabGuard app stops the monitor by creating this file, so the session is closed cleanly
    # (open incidents saved, clips flushed) instead of the process being killed.
    stop_flag = (cfg.path("live_dir") or Path("data/live")) / "stop_monitor.flag"
    stop_flag.unlink(missing_ok=True)

    try:
        for pkt in source:
            if stop_flag.exists():
                log.info("Stop requested from the LabGuard app")
                stop_flag.unlink(missing_ok=True)
                break
            ts = pkt.ts
            result = pipeline.process(pkt.frame, pkt.ts)

            for e in result.engine_events:
                ev = e.event
                who = "scene" if ev.track_id == SCENE_TRACK_ID else f"person #{ev.track_id}"
                if e.kind is EngineEventKind.RESOLVED:
                    log.info("RESOLVED  #%d %s %s after %.1fs (%s), peak risk %d", ev.event_id,
                             labels.get(ev.rule_id), who, ev.duration(pkt.ts), ev.end_reason, ev.peak_score)
                else:
                    log.warning("%-9s #%d %s %s - %s", e.kind.value, ev.event_id, labels.get(ev.rule_id), who,
                                ev.detail)

            now = time.perf_counter()
            fps = 0.9 * fps + 0.1 * (1.0 / max(now - last, 1e-6)) if fps else 1.0 / max(now - last, 1e-6)
            last = now

            # Blur first, then annotate: labels stay readable, faces never reach disk or the dashboard.
            base = blur_faces(pkt.frame, result.persons, blur_method) if blur else pkt.frame
            vis = render(base, result, pipeline.zones, labels, fps, pipeline.practical_session,
                         show_zones, show_skel)
            if stream is not None:
                stream.update(vis)
            if incidents is not None:
                incidents.on_frame(result, vis, fps)
            if args.save:
                if writer is None:
                    Path(args.save).parent.mkdir(parents=True, exist_ok=True)
                    h, w = vis.shape[:2]
                    out_fps = source.fps / source.every_n if src_type == "file" else 15.0
                    writer = cv2.VideoWriter(args.save, cv2.VideoWriter_fourcc(*"mp4v"), out_fps, (w, h))
                writer.write(vis)
            if not args.no_show:
                cv2.imshow("LabGuard AI", vis)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                if key == ord("p"):
                    pipeline.practical_session = not pipeline.practical_session
                    log.info("Practical-session mode %s", "ON" if pipeline.practical_session else "OFF")
                if key == ord("z"):
                    show_zones = not show_zones
                if key == ord("k"):
                    show_skel = not show_skel

            processed += 1
            if processed % 100 == 0:
                log.info("frames=%d fps=%.1f timings(ms)=%s", processed, fps,
                         {k: round(v, 1) for k, v in result.timings_ms.items()})
            if args.max_frames and processed >= args.max_frames:
                break
    except KeyboardInterrupt:
        pass
    finally:
        source.stop()
        if stream is not None:
            stream.stop()
        final_events = pipeline.shutdown(ts)
        for e in final_events:
            log.info("Closed open event #%d %s at shutdown", e.event.event_id, labels.get(e.event.rule_id))
        if incidents is not None:
            incidents.close(final_events, ts)
            log.info("Session %d saved to %s", incidents.session_id, cfg.get("storage.db_path"))
        if writer is not None:
            writer.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
