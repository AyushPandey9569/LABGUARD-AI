# LabGuard AI

Context-aware laboratory safety monitoring: YOLO11 detection + pose, ByteTrack, and a
**temporal reasoning engine** that turns noisy per-frame detections into verified,
risk-scored safety events.

## Quick start

Double-click **`LabGuard.bat`**. It starts the LabGuard application and opens it in its own window
(http://localhost:8501). Everything an operator needs is in the application:

| Page | Purpose |
|---|---|
| Overview | Safety status, what needs attention, key findings, last 24 hours |
| Activity | Right now: people in view per camera, what each is doing, PPE, items held, live event stream |
| Cameras | Live video of every camera (full frame rate), per-camera start/stop and session mode |
| Facility map | 2D floor plan with incidents placed where they happened, hotspots, per-room summary |
| Incidents | Filterable incident log, evidence (snapshot, clip, confidence), supervisor review |
| Analytics | Period comparison, trends, weekday x hour heatmap, per-violation and per-zone analysis, sessions |
| Reports | PDF safety report and CSV export |
| Zones | Click on a camera's image to draw its restricted and hazard zones |
| Notifications | Recipients, email / Telegram / Teams-Slack alerts, escalation tiers, daily summary, send log |
| Settings | Cameras, models, lab context, privacy, alerts and per-rule settings |

### Multiple cameras

Add cameras on Settings > Cameras: a webcam index, an IP camera URL (`rtsp://...`) or a video file.
Each camera runs in its own monitor process (`python main.py --camera cam2`) with its own zones,
live status and video stream (MJPEG on 127.0.0.1, port 8765 + n), so one camera failing never
affects the others. Incidents record their camera, and the facility map places them with that
camera's calibration.

### Notifications and escalation

`tools/notify_service.py` (started from the app, and with any camera when notifications are on)
sends each incident once to tier-1 recipients at or above their risk level. High and critical
incidents that are still not reviewed after 5 / 15 minutes (configurable) escalate to tier-2 /
tier-3 recipients, such as the safety manager and facility head; reviewing the incident stops
escalation. An optional daily summary goes to managers. Every message is logged. SMTP passwords
and bot tokens are kept in `.env`, and nothing is sent unless "Allow network alerts" is on.

Command line (development and research):

```powershell
pip install -r requirements.txt          # PyTorch with CUDA must already be installed
python -m pytest -q                      # unit tests, no camera needed
python main.py                           # monitor in a desktop window instead of the app
python main.py --source clip.mp4 --save outputs/annotated.mp4
python tools/demo_data.py --days 14      # simulated sessions to try the app without a camera
```

The simulated data is labelled "simulated demo" and the Analytics page warns when it is in view;
delete `data/labguard.db` before real use.

### Facility map

`configs/floorplan.json` describes the site as rooms (rectangles in metres) and cameras. Both can be
edited on the Facility map page. Each camera is calibrated with four floor points visible in its
image (image position 0-1, plan position in metres); a perspective transform then places every
incident, and every zone drawn on the camera image, on the plan.

The first run downloads `yolo11s-pose.pt` and `yolo11s.pt` (~20 MB each) from Ultralytics.
Live keys: `q` quit, `p` toggle practical-session mode, `z` zones, `k` skeleton.

## Incidents, evidence and privacy

- Each confirmed violation is stored in SQLite (`data/labguard.db`) with a plain-English explanation,
  its confidence history, a snapshot and a clip running from 5 s before to 5 s after confirmation
  (WebM, about 0.3 MB).
- Face blurring (off by default, `privacy.blur_faces: true` to enable) uses the pose head keypoints and is applied before anything is shown, stored or sent to the
  dashboard. There is no face detector and no face recognition.
- Events and evidence older than `privacy.retention_days` (default 30) are deleted automatically.
- Nothing leaves the machine unless `privacy.allow_network_alerts: true`. Even then, the optional
  Telegram alert sends text only.
- Application settings are saved in `configs/local.yaml` (ignored by git), which overrides the
  documented defaults without rewriting them. The monitor and the application run as
  separate processes and share data through `data/live/`, so reloading the application never
  interrupts monitoring.

## What works without a PPE model

| Rule | Needs | Works out of the box |
|---|---|---|
| V1 goggles, V2 lab coat, V3 gloves | fine-tuned PPE model | no - see `training/train.py` |
| V4 restricted zone, V5 lone worker | pose + zones | yes |
| V6 eating/drinking, V7 phone at hazard | COCO model | yes |
| V8 fall, V9 running | pose | yes |

Rules whose classes no detector provides are disabled automatically, with a log warning.

## Training the PPE model

```powershell
python training/download_datasets.py construction sh17   # + roboflow if ROBOFLOW_API_KEY is in .env
python training/build_dataset.py                         # merge -> data/datasets/labguard_ppe (see DATASET_CARD.md)
python training/train.py                                 # YOLO11s fine-tune -> models/labguard_ppe.pt
```

Sources: Ultralytics Construction-PPE (CC BY 4.0), SH17 (CC BY-NC-SA 4.0, research/education only)
and optionally Roboflow Universe lab-PPE projects. All are mapped to six classes: goggles, no_goggles,
gloves, no_gloves, lab_coat, no_lab_coat. SH17's missing-PPE labels are derived from its face, hand
and person boxes. Then set `models.ppe.weights: models/labguard_ppe.pt` in `configs/default.yaml`.

`models.ppe.mode: crops` runs the PPE model on each person crop, which makes small items like
goggles at 5 m roughly 4x larger in the model's input.

## Evaluation (Phase 6)

1. Record scenario clips with the laptop webcam. Press `r` to start/stop, and keys `1`-`9` to mark when
   violation V1-V9 starts and ends, which writes `data/clips/ground_truth.csv` for you:
   ```powershell
   python tools/record_clips.py --scenario goggles_removed
   python tools/record_clips.py --scenario compliant_work        # no violations: measures false alarms
   python tools/record_clips.py --scenario lone_worker --after-hours
   ```
2. Run the evaluations; results go to `outputs/eval/`:
   ```powershell
   python evaluation/ablation.py          # event P/R/F1, false alarms/h, latency for variants A-D
   python evaluation/detection_eval.py    # per-class PPE detection P/R/mAP
   python evaluation/benchmark_fps.py     # FPS, per-stage ms, GPU/CPU/RAM on GPU and CPU
   ```

Ablation variants: **A** frame-by-frame, **B** + tracking, **C** + temporal reasoning,
**D** + context rules (full system). The models run once per clip and all variants replay the same
cached detections, so any difference comes only from the reasoning layer.

Suggested clip set for the laptop webcam (stand 1.5-3 m away so your whole body is in view for falls
and running):

| Scenario | Rule | Clips | What to do |
|---|---|---|---|
| compliant_work | none | 4 x 2 min | work normally, wearing PPE |
| goggles_removed | V1 | 3 | take goggles off for ~15 s, put them back |
| no_coat | V2 | 2 | start without a coat, put one on |
| gloves_hazard | V3 | 3 | bare hands at a hazard zone, then at a normal desk |
| restricted_entry | V4 | 3 | walk past, then into, a restricted zone |
| lone_worker | V5 | 1 | alone, `--after-hours` |
| drinking | V6 | 3 | drink from a bottle; also scratch your face (hard negative) |
| phone_hazard | V7 | 2 | phone at the hazard zone vs. away from it |
| fall | V8 | 3 | lie down on a mat; also bend to pick something up (hard negative) |
| running | V9 | 2 | run vs. walk briskly |

## Layout

```
configs/           default.yaml, rules.yaml, zones.json (yours, starts empty), zones.example.json, bytetrack_labguard.yaml
labguard/
  ingestion/       webcam / RTSP / file reader (latest-frame-wins for live)
  detection/       YOLO pose tracker + object/PPE detectors with class mapping
  pose/            body regions, torso angle, foot point, speed
  association/     PPE / object -> person body region matching
  zones/           polygon zones with auto-rescaling
  reasoning/       rules.py (V1-V9 registry), temporal.py (state machine)
  scoring/         risk score 0-100 and level
  visualization/   live overlay
  pipeline.py      per-frame orchestration
tools/             draw_zones.py, record_clips.py, demo_data.py
training/          download_datasets.py, build_dataset.py, train.py
evaluation/        ablation.py, event_eval.py, cache.py, detection_eval.py, benchmark_fps.py
dashboard/app.py
tests/
main.py
```

## Known limitations

- Gloves at ~5 m are hard to see; V3 only trusts explicit `no_gloves` detections by default.
- One camera covers one view; people outside it are not counted (affects the lone-worker rule).
- Track IDs are not re-identified after someone leaves the frame, so repeat counts reset.
- The system supports supervisors; it does not replace them.
