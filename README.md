# LabGuard AI

Context-aware laboratory safety monitoring: YOLO11 detection + pose, ByteTrack, and a
**temporal reasoning engine** that turns noisy per-frame detections into verified,
risk-scored safety events.

## Quick start

```powershell
pip install -r requirements.txt          # PyTorch with CUDA must already be installed
python -m pytest -q                      # 45 unit tests, no camera needed
python tools/draw_zones.py              # draw restricted / hazard zones (none until you do)
python main.py                           # live webcam monitoring (records incidents + evidence)
streamlit run dashboard/app.py           # dashboard at http://localhost:8501 (second terminal)
python main.py --source clip.mp4 --save outputs/annotated.mp4
python main.py --frame-by-frame          # ablation baseline (no temporal reasoning)
python tools/demo_data.py                # simulated 3-minute session to demo the dashboard without a camera
```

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
- Dashboard tabs: Live feed, Incidents (filters, evidence, CSV), Analytics (KPIs, charts, location
  heatmap), Zones (edit and hot-reload), Reports (PDF/CSV). The monitor and dashboard run as
  separate processes and share data through `data/live/`, so reloading the dashboard never
  interrupts monitoring.

## What works without a PPE model

| Rule | Needs | Works out of the box |
|---|---|---|
| V1 goggles, V2 lab coat, V3 gloves | fine-tuned PPE model | no - see `training/train.py` |
| V4 restricted zone, V5 lone worker | pose + zones | yes |
| V6 eating/drinking, V7 phone at hazard | COCO model | yes |
| V8 fall, V9 running | pose | yes |

Rules whose classes no detector provides are disabled automatically, with a log warning.

## Adding the PPE model

1. Download a lab-safety PPE dataset in YOLO format (goggles / lab coat / gloves plus "no_" classes)
   into `data/datasets/<name>/`.
2. `python training/train.py --data data/datasets/<name>/data.yaml`
3. Set `models.ppe.weights` in `configs/default.yaml`, and check that every class name printed by
   the script maps to a LabGuard class (edit `class_maps.ppe` if not).

`models.ppe.mode: crops` runs the PPE model on each person crop, which makes small items like
goggles at 5 m roughly 4x larger in the model's input.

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
tools/draw_zones.py
training/train.py
tests/
main.py
```

## Known limitations

- Gloves at ~5 m are hard to see; V3 only trusts explicit `no_gloves` detections by default.
- One camera covers one view; people outside it are not counted (affects the lone-worker rule).
- Track IDs are not re-identified after someone leaves the frame, so repeat counts reset.
- The system supports supervisors; it does not replace them.
