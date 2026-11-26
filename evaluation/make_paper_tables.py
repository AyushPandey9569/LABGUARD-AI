"""Turn evaluation outputs into LaTeX tables for the paper.

    python evaluation/make_paper_tables.py      # reads outputs/eval/*.csv, writes paper/tables/*.tex

Each table falls back to a clearly marked placeholder if its CSV does not exist yet, so the
paper always compiles.
"""

from __future__ import annotations

import csv
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EVAL = ROOT / "outputs" / "eval"
TABLES = ROOT / "paper" / "tables"
FIGS = ROOT / "paper" / "figures"


def _rows(name: str) -> list[dict[str, str]] | None:
    p = EVAL / name
    if not p.exists():
        return None
    with open(p, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _esc(s: str) -> str:
    return s.replace("_", r"\_").replace("%", r"\%").replace("&", r"\&")


def _placeholder(caption: str, label: str, cols: int, note: str) -> str:
    return (f"\\begin{{table}}[t]\\centering\\caption{{{caption}}}\\label{{{label}}}\n"
            f"\\begin{{tabular}}{{{'c' * cols}}}\\toprule\n"
            f"\\multicolumn{{{cols}}}{{c}}{{\\textit{{Pending: {note}}}}}\\\\\\bottomrule\n"
            "\\end{tabular}\\end{table}\n")


def _f(v: str, d: int = 3) -> str:
    try:
        x = float(v)
    except (TypeError, ValueError):
        return "--"
    return "--" if x != x else f"{x:.{d}f}"  # NaN -> --


def detection_table() -> str:
    rows = _rows("detection.csv")
    cap, lab = "Per-class PPE detection results on the held-out validation split.", "tab:detection"
    if not rows:
        return _placeholder(cap, lab, 6, "run evaluation/detection\\_eval.py")
    body = "\n".join(f"{_esc(r['class'])} & {_f(r['precision'])} & {_f(r['recall'])} & {_f(r['f1'])} & "
                     f"{_f(r['mAP50'])} & {_f(r['mAP50_95'])} \\\\" for r in rows)
    return (f"\\begin{{table}}[t]\\centering\\caption{{{cap}}}\\label{{{lab}}}\n\\small\n"
            "\\begin{tabular}{lccccc}\\toprule\nClass & P & R & F1 & mAP@.5 & mAP@.5:.95\\\\\\midrule\n"
            f"{body}\n\\bottomrule\\end{{tabular}}\\end{{table}}\n")


def ablation_table() -> str:
    rows = _rows("ablation.csv")
    cap = ("Ablation study on the scripted scenario clips. All variants replay identical cached "
           "detections; differences come only from the reasoning layer.")
    lab = "tab:ablation"
    if not rows:
        return _placeholder(cap, lab, 6, "record clips, then run evaluation/ablation.py")
    short = {"A": "A: frame-by-frame", "B": "B: + tracking", "C": "C: + temporal", "D": "D: + context (full)"}
    body = "\n".join(
        f"{short.get(r['mode'], r['mode'])} & {_f(r['precision'])} & {_f(r['recall'])} & {_f(r['f1'])} & "
        f"{_f(r['false_alarms_per_hour'], 1)} & {_f(r['latency_mean_s'], 2)} \\\\" for r in rows)
    return (f"\\begin{{table}}[t]\\centering\\caption{{{cap}}}\\label{{{lab}}}\n\\small\n"
            "\\begin{tabular}{lccccc}\\toprule\nVariant & P & R & F1 & FA/h & Lat. (s)\\\\\\midrule\n"
            f"{body}\n\\bottomrule\\end{{tabular}}\\end{{table}}\n")


def benchmark_table() -> str:
    rows = _rows("benchmark.csv")
    cap, lab = "Runtime on a consumer laptop (1280$\\times$720 webcam).", "tab:benchmark"
    if not rows:
        return _placeholder(cap, lab, 6, "run evaluation/benchmark\\_fps.py")
    body = "\n".join(
        f"{_esc(r['device'].replace('NVIDIA GeForce ', ''))} & {_f(r['fps_end_to_end'], 1)} & "
        f"{_f(r['fps_compute_only'], 1)} & {_f(r['pose_track_ms'], 1)} & {_f(r['detect_ms'], 1)} & "
        f"{_f(r['reason_ms'], 2)} \\\\" for r in rows)
    return (f"\\begin{{table}}[t]\\centering\\caption{{{cap}}}\\label{{{lab}}}\n\\small\n"
            "\\begin{tabular}{lccccc}\\toprule\nDevice & FPS & FPS$_{comp}$ & Pose (ms) & Det. (ms) & "
            "Reason (ms)\\\\\\midrule\n"
            f"{body}\n\\bottomrule\\end{{tabular}}\\end{{table}}\n")


def dataset_table() -> str:
    p = ROOT / "data" / "datasets" / "labguard_ppe" / "stats.json"
    cap, lab = "Composition of the merged PPE training set (boxes per class).", "tab:dataset"
    if not p.exists():
        return _placeholder(cap, lab, 5, "run training/build\\_dataset.py")
    s = json.loads(p.read_text(encoding="utf-8"))
    classes = ["goggles", "no_goggles", "gloves", "no_gloves", "lab_coat", "no_lab_coat"]
    lines = []
    for src in sorted(s["images"]):
        imgs = s["images"][src]
        boxes = s["boxes"].get(src, {})
        lines.append(f"{_esc(src.replace('roboflow/', 'RF/'))} & {imgs.get('train', 0) + imgs.get('val', 0)} & "
                     + " & ".join(str(boxes.get(c, 0)) for c in classes) + " \\\\")
    return (f"\\begin{{table*}}[t]\\centering\\caption{{{cap}}}\\label{{{lab}}}\n\\small\n"
            "\\begin{tabular}{lccccccc}\\toprule\nSource & Images & goggles & no\\_goggles & gloves & no\\_gloves "
            "& lab\\_coat & no\\_lab\\_coat\\\\\\midrule\n" + "\n".join(lines)
            + "\n\\bottomrule\\end{tabular}\\end{table*}\n")


def main() -> None:
    TABLES.mkdir(parents=True, exist_ok=True)
    FIGS.mkdir(parents=True, exist_ok=True)
    for name, fn in (("detection", detection_table), ("ablation", ablation_table),
                     ("benchmark", benchmark_table), ("dataset", dataset_table)):
        (TABLES / f"{name}.tex").write_text(fn(), encoding="utf-8")
        print(f"paper/tables/{name}.tex")
    for fig in ("ablation.png",):
        if (EVAL / fig).exists():
            shutil.copy(EVAL / fig, FIGS / fig)
            print(f"paper/figures/{fig}")
    for fig in ("PR_curve.png", "confusion_matrix_normalized.png"):
        src = EVAL / "detection_plots" / fig
        if src.exists():
            shutil.copy(src, FIGS / fig)
            print(f"paper/figures/{fig}")


if __name__ == "__main__":
    main()
