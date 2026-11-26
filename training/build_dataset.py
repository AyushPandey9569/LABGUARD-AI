"""Merge the downloaded datasets into one LabGuard PPE dataset (YOLO format).

    python training/build_dataset.py                 # all sources found under data/datasets/raw
    python training/build_dataset.py --max-side 1280

Output: data/datasets/labguard_ppe/{images,labels}/{train,val}, data.yaml, and DATASET_CARD.md.

Classes (fixed order): goggles, no_goggles, gloves, no_gloves, lab_coat, no_lab_coat

Per source:
  Construction-PPE  goggles, no_goggle, gloves, no_gloves are used as-is.
  SH17              glasses -> goggles, gloves -> gloves, medical-suit -> lab_coat, and three
                    labels are DERIVED from its body-part boxes:
                      face  without overlapping glasses             -> no_goggles
                      hands without overlapping gloves              -> no_gloves
                      person without medical-suit / safety-suit     -> no_lab_coat (upper 65 % of the box)
  Roboflow lab sets class names are matched by keyword (goggle/glass, glove, coat, with "no"/"without").

Images are downscaled so the longest side is <= --max-side (training runs at 640, and SH17
originals are up to 8192 px), and exact duplicates (perceptual hash) are removed; a duplicate
that appears in both train and val is dropped from train to avoid validation leakage.
"""

from __future__ import annotations

import argparse
import collections
import json
import shutil
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import yaml
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from labguard.config import normalize_class_name  # noqa: E402
from labguard.utils.boxes import overlap_min  # noqa: E402

RAW = ROOT / "data" / "datasets" / "raw"
OUT = ROOT / "data" / "datasets" / "labguard_ppe"
CLASSES = ["goggles", "no_goggles", "gloves", "no_gloves", "lab_coat", "no_lab_coat"]
CID = {c: i for i, c in enumerate(CLASSES)}
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

Box = tuple[float, float, float, float]  # normalized x1, y1, x2, y2


@dataclass
class Item:
    source: str
    split: str  # train | val
    image: Path
    boxes: list[tuple[str, Box]] = field(default_factory=list)  # (LabGuard class, box)


# --------------------------------------------------------------------- label reading
def read_yolo(label: Path) -> list[tuple[int, Box]]:
    out: list[tuple[int, Box]] = []
    if not label.exists():
        return out
    for line in label.read_text(encoding="utf-8", errors="ignore").splitlines():
        parts = line.split()
        if len(parts) < 5:
            continue
        cls, vals = int(float(parts[0])), [float(v) for v in parts[1:]]
        if len(vals) == 4:  # cx cy w h
            cx, cy, w, h = vals
            box = (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)
        else:  # polygon x1 y1 x2 y2 ... -> bounding box
            xs, ys = vals[0::2], vals[1::2]
            box = (min(xs), min(ys), max(xs), max(ys))
        box = tuple(min(1.0, max(0.0, v)) for v in box)  # type: ignore[assignment]
        if box[2] - box[0] > 1e-4 and box[3] - box[1] > 1e-4:
            out.append((cls, box))
    return out


def label_for(image: Path) -> Path:
    parts = list(image.parts)
    idx = len(parts) - 1 - parts[::-1].index("images")
    parts[idx] = "labels"
    return Path(*parts).with_suffix(".txt")


def names_from_yaml(path: Path) -> list[str]:
    names = yaml.safe_load(path.read_text(encoding="utf-8"))["names"]
    return [names[k] for k in sorted(names)] if isinstance(names, dict) else list(names)


# --------------------------------------------------------------------- generic keyword mapping
def generic_class(name: str) -> str | None:
    n = normalize_class_name(name)
    negative = False
    for prefix in ("no ", "without ", "not ", "missing "):
        if n.startswith(prefix):
            negative, n = True, n[len(prefix):]
    for stem in ("goggle", "glove", "glass", "coat", "lab", "labcoat"):  # joined forms: "nogloves"
        if n.startswith("no" + stem):
            negative, n = True, n[2:]
            break
    if "goggle" in n or "glass" in n or "eye protect" in n or "eyewear" in n or "spectacle" in n:
        base = "goggles"
    elif "glove" in n:
        base = "gloves"
    elif "coat" in n:
        base = "lab_coat"
    else:
        return None
    if "sun" in n:  # sunglasses are not eye protection
        return None
    return f"no_{base}" if negative else base


# --------------------------------------------------------------------- sources
def construction_items() -> list[Item]:
    base = RAW / "construction-ppe" / "construction-ppe"
    if not base.exists():
        return []
    names = names_from_yaml(base / "data.yaml")
    mapping = {"goggles": "goggles", "no_goggle": "no_goggles", "gloves": "gloves", "no_gloves": "no_gloves"}
    items = []
    for split in ("train", "val"):
        for img in sorted((base / "images" / split).iterdir()):
            if img.suffix.lower() not in IMG_EXT:
                continue
            boxes = [(mapping[names[c]], b) for c, b in read_yolo(label_for(img)) if names[c] in mapping]
            items.append(Item("construction-ppe", split, img, boxes))
    return items


def _covered(box: Box, others: list[Box], thr: float) -> bool:
    return any(overlap_min(box, o) >= thr for o in others)


def sh17_items() -> list[Item]:
    ptr = RAW / "sh17_path.txt"
    if not ptr.exists():
        return []
    base = Path(ptr.read_text(encoding="utf-8").strip())
    images_dir = next((p for p in base.rglob("images") if p.is_dir()), None)
    if images_dir is None:
        print(f"SH17: no images/ folder under {base}")
        return []
    root = images_dir.parent
    names = ["person", "ear", "ear-mufs", "face", "face-guard", "face-mask", "foot", "tool", "glasses", "gloves",
             "helmet", "hands", "head", "medical-suit", "shoes", "safety-suit", "safety-vest"]
    split_of: dict[str, str] = {}
    for split, fname in (("train", "train_files.txt"), ("val", "val_files.txt")):
        f = next(iter(root.rglob(fname)), None)
        if f:
            for line in f.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    split_of[Path(line.strip().replace("\\", "/")).name] = split
    items = []
    for img in sorted(images_dir.iterdir()):
        if img.suffix.lower() not in IMG_EXT:
            continue
        split = split_of.get(img.name, "train")
        raw = [(names[c], b) for c, b in read_yolo(label_for(img)) if c < len(names)]
        by: dict[str, list[Box]] = collections.defaultdict(list)
        for n, b in raw:
            by[n].append(b)
        boxes: list[tuple[str, Box]] = []
        boxes += [("goggles", b) for b in by["glasses"]]
        boxes += [("gloves", b) for b in by["gloves"]]
        boxes += [("lab_coat", b) for b in by["medical-suit"]]
        # Faces narrower than 1.5 % of the image are too small to judge whether glasses are worn.
        boxes += [("no_goggles", b) for b in by["face"]
                  if (b[2] - b[0]) >= 0.015 and not _covered(b, by["glasses"] + by["face-guard"], 0.3)]
        # In SH17 "hands" means bare hands (only 4 % of gloves overlap a hands box).
        boxes += [("no_gloves", b) for b in by["hands"] if not _covered(b, by["gloves"], 0.3)]
        suits = by["medical-suit"] + by["safety-suit"]
        for b in by["person"]:
            # Only people >= 20 % of image height: clothing must be clearly visible, and this keeps
            # no_lab_coat from swamping the ~160 lab_coat (medical-suit) examples even more.
            if (b[3] - b[1]) >= 0.20 and not _covered(b, suits, 0.3):
                boxes.append(("no_lab_coat", (b[0], b[1], b[2], b[1] + 0.65 * (b[3] - b[1]))))
        items.append(Item("sh17", split, img, boxes))
    return items


def roboflow_items() -> list[Item]:
    items = []
    for proj in sorted((RAW / "roboflow").glob("*")) if (RAW / "roboflow").exists() else []:
        yml = next(iter(proj.glob("data.yaml")), None)
        if not proj.is_dir() or yml is None:
            continue
        names = names_from_yaml(yml)
        mapped = {i: generic_class(n) for i, n in enumerate(names)}
        print(f"  {proj.name}: " + ", ".join(f"{n}->{mapped[i] or '-'}" for i, n in enumerate(names)))
        for split_dir, split in (("train", "train"), ("valid", "val"), ("test", "val")):
            d = proj / split_dir / "images"
            if not d.exists():
                continue
            for img in sorted(d.iterdir()):
                if img.suffix.lower() not in IMG_EXT:
                    continue
                boxes = [(mapped[c], b) for c, b in read_yolo(label_for(img)) if mapped.get(c)]
                items.append(Item(f"roboflow/{proj.name}", split, img, boxes))
    return items


# --------------------------------------------------------------------- image processing (worker)
def _process(args: tuple[str, str, int]) -> tuple[str, str | None]:
    src, dst, max_side = args
    try:
        with Image.open(src) as im:
            im.draft("RGB", (max_side, max_side))  # fast reduced JPEG decode for huge photos
            im = ImageOps.exif_transpose(im).convert("RGB")
            im.thumbnail((max_side, max_side), Image.LANCZOS)
            small = np.asarray(im.convert("L").resize((9, 8), Image.BILINEAR), dtype=np.int16)
            dhash = "".join("1" if v else "0" for v in (small[:, 1:] > small[:, :-1]).flatten())
            Path(dst).parent.mkdir(parents=True, exist_ok=True)
            im.save(dst, "JPEG", quality=90)
        return dst, f"{int(dhash, 2):016x}"
    except Exception as exc:  # corrupt image: skip it
        print(f"  skip {src}: {exc}")
        return dst, None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-side", type=int, default=1280)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    print("Collecting sources...")
    items = construction_items() + sh17_items() + roboflow_items()
    if not items:
        sys.exit("No datasets found under data/datasets/raw - run training/download_datasets.py first")
    if OUT.exists():
        shutil.rmtree(OUT)

    jobs, dst_of = [], {}
    for i, it in enumerate(items):
        stem = f"{it.source.replace('/', '_')}_{i:06d}"
        dst = OUT / "images" / it.split / f"{stem}.jpg"
        dst_of[i] = dst
        jobs.append((str(it.image), str(dst), args.max_side))

    print(f"Resizing {len(jobs)} images (max side {args.max_side}) with {args.workers} workers...")
    hashes: dict[int, str | None] = {}
    with ProcessPoolExecutor(args.workers) as pool:
        for i, (_, h) in enumerate(pool.map(_process, jobs, chunksize=16)):
            hashes[i] = h
            if i % 500 == 0:
                print(f"  {i}/{len(jobs)}")

    # Duplicates: keep one copy; prefer val so train never contains a val image.
    first_seen: dict[str, int] = {}
    order = sorted(range(len(items)), key=lambda i: items[i].split != "val")
    dropped = collections.Counter()
    keep = set()
    for i in order:
        h = hashes[i]
        if h is None:
            dropped["unreadable"] += 1
            continue
        if h in first_seen:
            dropped["duplicate"] += 1
            dst_of[i].unlink(missing_ok=True)
            continue
        first_seen[h] = i
        keep.add(i)

    counts = collections.defaultdict(collections.Counter)  # source -> class -> n
    img_counts = collections.defaultdict(collections.Counter)  # source -> split -> n
    for i in sorted(keep):
        it = items[i]
        lbl = OUT / "labels" / it.split / f"{dst_of[i].stem}.txt"
        lbl.parent.mkdir(parents=True, exist_ok=True)
        lines = []
        for cls, (x1, y1, x2, y2) in it.boxes:
            lines.append(f"{CID[cls]} {(x1 + x2) / 2:.6f} {(y1 + y2) / 2:.6f} {x2 - x1:.6f} {y2 - y1:.6f}")
            counts[it.source][cls] += 1
        lbl.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        img_counts[it.source][it.split] += 1

    (OUT / "data.yaml").write_text(yaml.safe_dump({
        "path": str(OUT).replace("\\", "/"), "train": "images/train", "val": "images/val",
        "names": dict(enumerate(CLASSES))}, sort_keys=False), encoding="utf-8")

    total = collections.Counter()
    for c in counts.values():
        total.update(c)
    lines = ["# LabGuard PPE dataset card", "",
             f"Built by training/build_dataset.py (max side {args.max_side} px). Dropped: {dict(dropped)}.", "",
             "| Source | train imgs | val imgs | " + " | ".join(CLASSES) + " |",
             "|---|---|---|" + "---|" * len(CLASSES)]
    for src in sorted(img_counts):
        lines.append(f"| {src} | {img_counts[src]['train']} | {img_counts[src]['val']} | "
                     + " | ".join(str(counts[src][c]) for c in CLASSES) + " |")
    lines.append(f"| **total** | {sum(v['train'] for v in img_counts.values())} | "
                 f"{sum(v['val'] for v in img_counts.values())} | " + " | ".join(str(total[c]) for c in CLASSES) + " |")
    lines += ["", "Licenses: Construction-PPE CC BY 4.0 (Ultralytics); SH17 CC BY-NC-SA 4.0 (research/education only);",
              "Roboflow projects: see each data/datasets/raw/roboflow/*/SOURCE.txt.",
              "SH17 no_goggles / no_gloves / no_lab_coat labels are derived from its face / hands / person boxes."]
    (OUT / "DATASET_CARD.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (OUT / "stats.json").write_text(json.dumps({"images": img_counts, "boxes": counts, "dropped": dropped},
                                               indent=2, default=dict), encoding="utf-8")
    print("\n".join(lines))
    print(f"\nDataset ready: {OUT / 'data.yaml'}")


if __name__ == "__main__":
    main()
