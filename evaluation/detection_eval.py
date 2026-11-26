"""Detection-level evaluation of the PPE model: precision, recall, F1, mAP@0.5, mAP@0.5:0.95 per class.

    python evaluation/detection_eval.py                                   # models/labguard_ppe.pt on the val split
    python evaluation/detection_eval.py --weights models/labguard_ppe.pt --data data/datasets/labguard_ppe/data.yaml

Writes outputs/eval/detection.md and detection.csv (plus Ultralytics plots: PR curves, confusion matrix).
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    root = Path(__file__).resolve().parent.parent
    ap.add_argument("--weights", default=str(root / "models" / "labguard_ppe.pt"))
    ap.add_argument("--data", default=str(root / "data" / "datasets" / "labguard_ppe" / "data.yaml"))
    ap.add_argument("--split", default="val")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--out", default=str(root / "outputs" / "eval"))
    args = ap.parse_args()

    from ultralytics import YOLO

    if not Path(args.weights).exists():
        raise SystemExit(f"No trained model at {args.weights} - run python training/train.py first "
                         "(training in progress writes it when it finishes).")
    model = YOLO(args.weights)
    m = model.val(data=args.data, split=args.split, imgsz=args.imgsz, plots=True, project=args.out,
                  name="detection_plots", exist_ok=True, verbose=False)
    names = model.names
    rows = []
    for i, cls_idx in enumerate(m.box.ap_class_index):
        p, r = float(m.box.p[i]), float(m.box.r[i])
        rows.append({
            "class": names[int(cls_idx)],
            "precision": p,
            "recall": r,
            "f1": 2 * p * r / (p + r) if p + r else 0.0,
            "mAP50": float(m.box.ap50[i]),
            "mAP50_95": float(m.box.ap[i]),
        })
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "detection.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        for r in rows:
            w.writerow({k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()})
    lines = [f"# PPE detection results ({args.split} split)", "",
             f"Weights: `{args.weights}`  Data: `{args.data}`  imgsz {args.imgsz}", "",
             "| Class | Precision | Recall | F1 | mAP@0.5 | mAP@0.5:0.95 |", "|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['class']} | {r['precision']:.3f} | {r['recall']:.3f} | {r['f1']:.3f} | "
                     f"{r['mAP50']:.3f} | {r['mAP50_95']:.3f} |")
    lines.append(f"| **all** | {m.box.mp:.3f} | {m.box.mr:.3f} | - | **{m.box.map50:.3f}** | {m.box.map:.3f} |")
    (out / "detection.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
