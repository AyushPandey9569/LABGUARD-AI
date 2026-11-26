"""PDF safety report built with matplotlib (no extra dependency).

Page 1: summary KPIs + level breakdown.  Page 2: charts.
Pages 3+: incident log with explanations, then evidence snapshots of the
highest-risk incidents.
"""

from __future__ import annotations

import io
import textwrap
from datetime import datetime
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402

from labguard.reports import analytics as an  # noqa: E402

A4 = (8.27, 11.69)
LEVEL_COLORS = {"LOW": "#e0b000", "MEDIUM": "#f08c00", "HIGH": "#d62828", "CRITICAL": "#9d0191"}


def _fmt(v: float | None, unit: str = "", digits: int = 1) -> str:
    return "-" if v is None or pd.isna(v) else f"{v:.{digits}f}{unit}"


def _text_page(pdf: PdfPages, title: str, lines: list[str], font: int = 9) -> None:
    per_page = 62
    for start in range(0, max(len(lines), 1), per_page):
        fig = plt.figure(figsize=A4)
        fig.text(0.07, 0.95, title + ("" if start == 0 else " (cont.)"), fontsize=14, weight="bold")
        fig.text(0.07, 0.92, "\n".join(lines[start:start + per_page]), fontsize=font, va="top", family="monospace")
        pdf.savefig(fig)
        plt.close(fig)


def build_pdf(
    events: list[dict[str, Any]],
    sessions: list[dict[str, Any]],
    zone_names: dict[str, str],
    period: tuple[datetime, datetime],
    out: str | Path | None = None,
    max_snapshots: int = 6,
) -> bytes:
    df = an.events_frame(events)
    k = an.kpis(df, sessions)
    buf = io.BytesIO()
    with PdfPages(buf) as pdf:
        # ---------------------------------------------------------------- page 1
        fig = plt.figure(figsize=A4)
        fig.text(0.07, 0.94, "LabGuard AI - Laboratory Safety Report", fontsize=18, weight="bold")
        fig.text(0.07, 0.91, f"Period: {period[0]:%Y-%m-%d %H:%M}  to  {period[1]:%Y-%m-%d %H:%M}", fontsize=10)
        fig.text(0.07, 0.89, f"Generated: {datetime.now():%Y-%m-%d %H:%M}", fontsize=10, color="gray")
        rows = [
            ("Confirmed incidents", str(k["total"])),
            ("Critical / High", f"{k['critical']} / {k['high']}"),
            ("Still active", str(k["active"])),
            ("Monitored person-hours", _fmt(k["person_hours"], " h", 2)),
            ("PPE & behaviour compliance", _fmt(k["compliance_pct"], " %")),
            ("Mean time to confirm", _fmt(k["mean_latency_s"], " s")),
            ("Mean incident duration", _fmt(k["mean_duration_s"], " s")),
        ]
        ax = fig.add_axes((0.07, 0.6, 0.86, 0.26))
        ax.axis("off")
        table = ax.table(cellText=rows, colLabels=["Metric", "Value"], loc="upper left", cellLoc="left",
                         colWidths=[0.6, 0.4])
        table.scale(1, 1.8)
        table.set_fontsize(11)
        lv = an.by_level(df)
        ax2 = fig.add_axes((0.12, 0.2, 0.76, 0.3))
        ax2.bar(lv["level"], lv["count"], color=[LEVEL_COLORS[x] for x in lv["level"]])
        ax2.set_title("Incidents by peak risk level")
        ax2.spines[["top", "right"]].set_visible(False)
        fig.text(0.07, 0.08, textwrap.fill(
            "Incidents are confirmed by LabGuard's temporal reasoning engine (persistence + K-of-N frame voting), "
            "not single-frame detections. Faces in all evidence are blurred. This report supports, and does not "
            "replace, human supervision.", 110), fontsize=8, color="gray")
        pdf.savefig(fig)
        plt.close(fig)

        # ---------------------------------------------------------------- page 2
        if not df.empty:
            fig, axes = plt.subplots(3, 1, figsize=A4)
            t = an.by_type(df)
            axes[0].barh(t["label"], t["count"], color="#3a6ea5")
            axes[0].invert_yaxis()
            axes[0].set_title("Incidents by violation type")
            h = df.groupby("hour").size()
            axes[1].bar(h.index, h.values, width=0.035, color="#3a6ea5")
            axes[1].set_title("Incidents per hour")
            axes[1].tick_params(axis="x", rotation=30)
            z = an.by_zone(df, zone_names)
            if z.empty:
                axes[2].text(0.5, 0.5, "No zone-linked incidents", ha="center", va="center")
                axes[2].axis("off")
            else:
                axes[2].barh(z["zone"], z["count"], color="#f08c00")
                axes[2].invert_yaxis()
                axes[2].set_title("Incidents by zone")
            for a in axes:
                a.spines[["top", "right"]].set_visible(False)
            fig.tight_layout(pad=3)
            pdf.savefig(fig)
            plt.close(fig)

            # ------------------------------------------------------------ incident log
            lines: list[str] = []
            for _, r in df.sort_values("confirm_ts").iterrows():
                lines.append(f"#{r['id']:<5} {r['confirm_time']:%m-%d %H:%M:%S}  {str(r['peak_level']):8s} "
                             f"{r['peak_score']:>3}  {r['label']}")
                lines += ["        " + ln for ln in textwrap.wrap(str(r["explanation"] or ""), 88)]
                lines.append("")
            _text_page(pdf, "Incident log", lines, font=7.5)

            # ------------------------------------------------------------ evidence
            top = df[df["snapshot_path"].notna()].sort_values("peak_score", ascending=False).head(max_snapshots)
            if not top.empty:
                fig, axes = plt.subplots(3, 2, figsize=A4)
                for ax, (_, r) in zip(axes.flat, top.iterrows()):
                    try:
                        ax.imshow(plt.imread(r["snapshot_path"]))
                    except (FileNotFoundError, OSError, SyntaxError):
                        ax.text(0.5, 0.5, "snapshot missing", ha="center")
                    ax.set_title(f"#{r['id']} {r['label']} - {r['peak_level']} {r['peak_score']}", fontsize=8)
                    ax.axis("off")
                for ax in list(axes.flat)[len(top):]:
                    ax.axis("off")
                fig.suptitle("Evidence - highest-risk incidents (faces blurred)", fontsize=12)
                fig.tight_layout()
                pdf.savefig(fig)
                plt.close(fig)
    data = buf.getvalue()
    if out:
        Path(out).write_bytes(data)
    return data
