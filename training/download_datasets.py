"""Download the source datasets for the LabGuard PPE model.

    python training/download_datasets.py construction   # Ultralytics Construction-PPE (178 MB)
    python training/download_datasets.py sh17           # SH17 from Kaggle (13.3 GB, kagglehub cache on C:)
    python training/download_datasets.py roboflow       # lab PPE sets from Roboflow Universe
                                                        #   needs $env:ROBOFLOW_API_KEY (free account)

Everything lands under data/datasets/raw/<name>/. Run training/build_dataset.py afterwards.
Roboflow is called through its REST API so the `roboflow` pip package (which replaces
opencv-python with a headless build) is not needed.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "datasets" / "raw"

CONSTRUCTION_URL = "https://github.com/ultralytics/assets/releases/download/v0.0.0/construction-ppe.zip"
SH17_HANDLE = "mugheesahmad/sh17-dataset-for-ppe-detection"

# Roboflow Universe lab-PPE projects (workspace, project). Latest version is used.
ROBOFLOW_PROJECTS = [
    ("masters-ppe", "lab-ppe"),                      # glasses/gloves/lab coat/mask + "No" variants
    ("abdzah", "lab-ezb99-eobmm"),                   # goggles, gloves, labcoat, No_gloves (CC BY 4.0)
    ("yeong-tsxup", "lab-ezb99"),                    # goggles, gloves, lab coat
    ("yn-s-lmdke", "chemical_safety_equipment-39zbe"),  # lab coat, latex gloves, safety glasses, no-gloves
    ("uaeu-oc33o", "safety-zvbbw"),                  # gloves, lab coat
    ("ppe-detection-bq0du", "ppe-detection-jk137"),  # glasses, gloves, lab coat, no-gloves ...
]


def _fetch(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "labguard-dataset-download"})
    with urllib.request.urlopen(req, timeout=60) as resp, open(dest, "wb") as f:
        total = int(resp.headers.get("Content-Length") or 0)
        done = 0
        while chunk := resp.read(1 << 20):
            f.write(chunk)
            done += len(chunk)
            if total:
                print(f"\r  {dest.name}: {done / 1e6:7.1f} / {total / 1e6:.1f} MB", end="", flush=True)
    print()


def _unzip(archive: Path, out: Path) -> None:
    with zipfile.ZipFile(archive) as z:
        z.extractall(out)
    archive.unlink()


def construction() -> None:
    out = RAW / "construction-ppe"
    if (out / "construction-ppe").exists() or (out / "images").exists():
        print("construction-ppe already downloaded")
        return
    archive = RAW / "construction-ppe.zip"
    _fetch(CONSTRUCTION_URL, archive)
    _unzip(archive, out)
    print(f"construction-ppe -> {out}")


def sh17() -> None:
    import kagglehub

    path = Path(kagglehub.dataset_download(SH17_HANDLE))
    link = RAW / "sh17_path.txt"
    link.parent.mkdir(parents=True, exist_ok=True)
    link.write_text(str(path), encoding="utf-8")
    print(f"SH17 -> {path} (location saved in {link})")


def _api_key() -> str | None:
    """ROBOFLOW_API_KEY from the environment or from a git-ignored .env file in the project root."""
    if os.environ.get("ROBOFLOW_API_KEY"):
        return os.environ["ROBOFLOW_API_KEY"]
    env = ROOT / ".env"
    if env.exists():
        for line in env.read_text(encoding="utf-8").splitlines():
            if line.strip().startswith("ROBOFLOW_API_KEY="):
                return line.split("=", 1)[1].strip().strip('"').strip("'") or None
    return None


def roboflow() -> None:
    key = _api_key()
    if not key:
        sys.exit("No Roboflow key. Add a line  ROBOFLOW_API_KEY=<your key>  to the .env file in the project root\n"
                 "(key: https://app.roboflow.com/settings/api - free account).")
    for ws, project in ROBOFLOW_PROJECTS:
        out = RAW / "roboflow" / f"{ws}__{project}"
        if out.exists():
            print(f"{ws}/{project} already downloaded")
            continue
        try:
            with urllib.request.urlopen(f"https://api.roboflow.com/{ws}/{project}?api_key={key}", timeout=30) as r:
                info = json.load(r)
            versions = info.get("versions") or []
            if not versions:
                print(f"{ws}/{project}: no published versions, skipped")
                continue
            version = max(int(v["id"].rsplit("/", 1)[-1]) for v in versions)
            url = f"https://api.roboflow.com/{ws}/{project}/{version}/yolov11?api_key={key}"
            with urllib.request.urlopen(url, timeout=120) as r:
                export = json.load(r)
            link = export.get("export", {}).get("link")
            if not link:
                print(f"{ws}/{project} v{version}: export not ready, re-run later")
                continue
            archive = RAW / "roboflow" / f"{ws}__{project}.zip"
            print(f"{ws}/{project} v{version}")
            _fetch(link, archive)
            _unzip(archive, out)
            (out / "SOURCE.txt").write_text(
                f"https://universe.roboflow.com/{ws}/{project}/dataset/{version}\n"
                f"license: {info.get('project', {}).get('license', 'see project page')}\n", encoding="utf-8")
        except Exception as exc:  # one bad project must not stop the rest
            print(f"{ws}/{project}: failed ({exc}), skipped")
            shutil.rmtree(out, ignore_errors=True)


if __name__ == "__main__":
    jobs = {"construction": construction, "sh17": sh17, "roboflow": roboflow}
    names = sys.argv[1:] or list(jobs)
    for n in names:
        jobs[n]()
