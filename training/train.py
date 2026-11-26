"""Fine-tune a YOLO model for lab PPE (goggles, lab coat, gloves and their "no_" classes).

1. Download a lab-safety / PPE dataset in YOLOv8/YOLO11 format (e.g. from Roboflow Universe)
   into data/datasets/<name>/ so that data/datasets/<name>/data.yaml exists.
2. python training/train.py --data data/datasets/<name>/data.yaml
3. Set models.ppe.weights in configs/default.yaml to the printed best.pt path
   and make sure the dataset class names appear in class_maps.ppe.

Defaults fit an RTX 4050 laptop GPU (6 GB): yolo11s, 640 px, batch 16, ~1-2 h for 80 epochs on ~5k images.
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from labguard.config import load_config, normalize_class_name  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/datasets/labguard_ppe/data.yaml", help="dataset data.yaml")
    ap.add_argument("--model", default="yolo11s.pt")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--name", default="labguard_ppe")
    ap.add_argument("--device", default="0")
    args = ap.parse_args()

    from ultralytics import YOLO

    model = YOLO(args.model)
    model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        name=args.name,
        project="runs/train",
        patience=20,
        cos_lr=True,
        close_mosaic=10,
        # Lab-relevant augmentation: lighting changes and blur from motion / distance.
        hsv_v=0.5,
        degrees=5.0,
        scale=0.6,
        fliplr=0.5,
        mosaic=1.0,
        mixup=0.1,
        plots=True,
    )
    best = Path(model.trainer.best)
    out = Path("models") / f"{args.name}.pt"
    out.parent.mkdir(exist_ok=True)
    shutil.copy(best, out)
    print(f"\nBest weights: {best}\nCopied to:    {out}")

    metrics = YOLO(str(out)).val(data=args.data, imgsz=args.imgsz, split="val", plots=True)
    print(f"Val mAP@0.5 = {metrics.box.map50:.3f}   mAP@0.5:0.95 = {metrics.box.map:.3f}")

    cmap = load_config().class_map("ppe")
    names = YOLO(str(out)).names
    print("\nClass mapping check (dataset name -> LabGuard class):")
    for n in names.values():
        print(f"  {n:25s} -> {cmap.get(normalize_class_name(n), 'NOT MAPPED - add to class_maps.ppe')}")
    print(f"\nNow set models.ppe.weights: {out.as_posix()} in configs/default.yaml")


if __name__ == "__main__":
    main()
