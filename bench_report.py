#!/usr/bin/env python3
"""
Plots and a summary table for tts-load-bench records.

  python bench_report.py --runs artifacts/records/drama3.1x6000pro.sglang-omni [more runs ...] --out-dir plots/drama3
  python bench_report.py --reports-dir artifacts/records --only dialog --out-dir plots/all

Input: run folders (<run>/run.jsonl) or *.jsonl files. Output in --out-dir:
  summary.csv          one row per profile of every run (the table view of every plot)
  <family>.png         small multiples vs concurrency for one profile family (fixed, dialog, ...);
                       one line per variant (transport / pipeline depth / text length), per run when several runs
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd
    from tqdm import tqdm
except ImportError as exc:  # pragma: no cover
    raise SystemExit("bench_report.py needs pandas, matplotlib, tqdm: pip install -r requirements.txt") from exc

# Categorical slots in fixed order (validated: light surface, 6 slots; 3 of them < 3:1 contrast, hence
# end-of-line labels, a marker shape per series and summary.csv as the table view).
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
MARKERS = ["o", "s", "D", "^", "v", "P", "X", "h"]
SURFACE, INK, INK_2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"

# (column in summary.csv, panel title, reference line: None | ("y", value) | "diagonal", percent axis)
PANELS: List[Tuple[str, str, Any, bool]] = [
    ("ttfa_p95", "TTFA реплики p95, с", None, False),
    ("playback_start_p95", "Старт воспроизведения p95, с", None, False),
    ("segment_ttfa_p95", "TTFA сегмента p95, с", None, False),
    ("segment_rtf_p95", "RTF сегмента p95 (< 1 — быстрее реального времени)", ("y", 1.0), False),
    ("stall_turns_rate", "Реплики с запинкой", None, True),
    ("inter_segment_gap_p95", "Пауза между сегментами p95, с", None, False),
    ("audio_sec_per_sec", "Секунд речи в секунду (пунктир = concurrency)", "diagonal", False),
    ("success_rate", "Успешные реплики", None, True),
]


def get(d: Any, path: str) -> Any:
    for k in path.split("."):
        if not isinstance(d, dict):
            return None
        d = d.get(k)
    return d


def find_jsonl(paths: List[str]) -> List[Path]:
    out: List[Path] = []
    for raw in paths:
        p = Path(raw).expanduser().resolve()
        if p.is_file():
            out.append(p)
        elif (p / "run.jsonl").is_file():
            out.append(p / "run.jsonl")
        elif p.is_dir():
            out.extend(sorted(p.glob("*/run.jsonl")) or sorted(p.glob("*.jsonl")))
        else:
            raise SystemExit(f"not found: {p}")
    if not out:
        raise SystemExit("no records found")
    return out


def run_label(path: Path) -> str:
    return path.parent.name if path.name == "run.jsonl" else path.stem


def variant(meta: Dict[str, Any]) -> str:
    t = meta.get("transport")
    parts = [f"http d{meta.get('pipeline_depth')}" if t == "http" else str(t)]
    if meta.get("target_chars") is not None:
        parts.append(f"{meta['target_chars']} симв.")
    if meta.get("segment_interval_ms"):
        parts.append(f"интервал {meta['segment_interval_ms']:g} мс")
    return ", ".join(parts)


def flatten(row: Dict[str, Any], label: str) -> Dict[str, Any]:
    m, r = row.get("meta", {}), row.get("recorder", {})
    finish = r.get("finish_reasons") or {}
    dev0 = (get(row, "gpu.devices") or [{}])[0]
    return {
        "run": label,
        "profile": m.get("run_name"),
        "family": get(m, "profile.base_name") or m.get("run_name"),
        "variant": variant(m),
        "mode": m.get("mode"),
        "transport": m.get("transport"),
        "pipeline_depth": m.get("pipeline_depth"),
        "target_chars": m.get("target_chars"),
        "concurrency": m.get("concurrency"),
        "turns": get(r, "turns.total"),
        "success_rate": get(r, "turns.success_rate"),
        "ttfa_p50": get(r, "ttfa_sec.p50"),
        "ttfa_p95": get(r, "ttfa_sec.p95"),
        "playback_start_p95": get(r, "playback_start_sec.p95"),
        "segment_ttfa_p50": get(r, "segment_ttfa_sec.p50"),
        "segment_ttfa_p95": get(r, "segment_ttfa_sec.p95"),
        "segment_rtf_p50": get(r, "segment_rtf.p50"),
        "segment_rtf_p95": get(r, "segment_rtf.p95"),
        "stall_turns_rate": get(r, "playback.turns_with_stall_rate"),
        "inter_segment_gap_p95": get(r, "inter_segment_gap_sec.p95"),
        "audio_sec_per_sec": get(r, "throughput.audio_sec_per_sec"),
        "turns_per_sec": get(r, "throughput.turns_per_sec"),
        "finish_length_rate": (finish.get("length", 0) / sum(finish.values())) if finish else None,
        "server_extra_splits": get(r, "segments.server_extra_splits"),
        "gpu_util_p50": get(dev0, "util_pct.p50"),
        "gpu_mem_max_mb": get(dev0, "mem_used_mb.max"),
        "duration_sec": m.get("duration_sec"),
    }


def style_axes(ax, title: str, conc: List[int]) -> None:
    ax.set_facecolor(SURFACE)
    ax.set_title(title, loc="left", fontsize=9.5, color=INK, pad=6)
    ax.set_xscale("log", base=2)
    ax.set_xticks(conc)
    ax.set_xticklabels([str(c) for c in conc], fontsize=8, color=MUTED)
    ax.minorticks_off()
    ax.tick_params(axis="y", labelsize=8, colors=MUTED, length=0)
    ax.tick_params(axis="x", length=0)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)


def finish_y(ax, values: List[float], ref: Any, percent: bool) -> None:
    """Y range after the data is drawn (fixing it earlier freezes autoscale and clips lines)."""
    if percent:
        ax.set_ylim(0, 1.05)
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
        return
    top = max(values + [ref[1] if isinstance(ref, tuple) else 0] + [1e-9])
    ax.set_ylim(0, top * 1.12)


LABEL_SIZE, LABEL_OFFSET_PT = 7.5, 6


def reserve_label_room(fig, ax, ends: List[Tuple[float, float, str]]) -> None:
    """Widen the log2 x range to the right so the longest end-of-line label fits inside the panel."""
    if not ends:
        return
    renderer = fig.canvas.get_renderer()
    widest = 0.0
    for *_, text in ends:
        t = matplotlib.text.Text(text=text, fontsize=LABEL_SIZE)
        t.set_figure(fig)
        widest = max(widest, t.get_window_extent(renderer).width)
    need_px = widest + (LABEL_OFFSET_PT + 4) * fig.dpi / 72.0
    ax_px = ax.get_window_extent(renderer).width
    frac = min(need_px / ax_px, 0.45)
    x0, x1 = ax.get_xlim()
    span = math.log2(x1 / x0)
    ax.set_xlim(x0, x0 * 2 ** (span / (1 - frac)))


def place_end_labels(fig, ax, ends: List[Tuple[float, float, str]], min_gap_pt: float = 10.0) -> None:
    """Direct labels at line ends, pushed apart vertically so equal values do not overprint; a stack that
    would rise above the panel is moved down into it."""
    if not ends:
        return
    to_pt = 72.0 / fig.dpi
    pts = sorted(((ax.transData.transform((x, y))[1] * to_pt, x, y, t) for x, y, t in ends))
    placed: List[float] = []
    for y_pt, *_ in pts:
        placed.append(y_pt if not placed else max(y_pt, placed[-1] + min_gap_pt))
    top_pt = ax.get_window_extent().y1 * to_pt
    overflow = placed[-1] - top_pt
    if overflow > 0:
        placed = [p - overflow for p in placed]
    for (y_pt, x, y, text), target in zip(pts, placed):
        ax.annotate(text, (x, y), xytext=(LABEL_OFFSET_PT, target - y_pt), textcoords="offset points",
                    fontsize=LABEL_SIZE, color=INK_2, va="center", annotation_clip=False)


def plot_family(df: pd.DataFrame, family: str, out: Path, dpi: int, multi_run: bool) -> None:
    keys = sorted(df.apply(lambda x: (x["run"], x["variant"]), axis=1).unique())
    if len(keys) > len(SERIES):
        raise SystemExit(f"{family}: {len(keys)} series > {len(SERIES)}; narrow it with --runs / --only")
    conc = sorted(int(c) for c in df["concurrency"].dropna().unique())
    direct = not multi_run and len(keys) <= 4      # legend always; direct labels only for a few series
    fig, axes = plt.subplots(2, 4, figsize=(17, 7.6), facecolor=SURFACE)
    panel_ends = []
    for ax, (col, title, ref, percent) in zip(axes.flat, PANELS):
        style_axes(ax, title, conc)
        if ref == "diagonal":
            ax.plot(conc, conc, linestyle=(0, (3, 3)), color=MUTED, linewidth=1)
        elif isinstance(ref, tuple):
            ax.axhline(ref[1], linestyle=(0, (3, 3)), color=MUTED, linewidth=1)
        ends, values = [], []
        for i, key in enumerate(keys):
            s = df[(df["run"] == key[0]) & (df["variant"] == key[1])].sort_values("concurrency")
            s = s[s[col].notna()]
            if s.empty:
                continue
            ax.plot(s["concurrency"], s[col], color=SERIES[i], linewidth=2, marker=MARKERS[i], markersize=5,
                    markeredgecolor=SURFACE, markeredgewidth=1.5, solid_capstyle="round")
            values += [float(v) for v in s[col]]
            ends.append((float(s["concurrency"].iloc[-1]), float(s[col].iloc[-1]), key[1]))
        if not values:   # e.g. inter-segment gaps of one-segment turns (fixed_text)
            for line in list(ax.lines):
                line.remove()
            ax.set_ylim(0, 1)
            ax.set_yticks([])
            ax.text(0.5, 0.5, "нет данных в этой серии", transform=ax.transAxes, ha="center", va="center",
                    fontsize=9, color=MUTED)
            panel_ends.append((ax, ends))
            continue
        if ref == "diagonal":
            values += [float(c) for c in conc if c <= max(values + [1])]
        finish_y(ax, values, ref, percent)
        if len(conc) == 1:
            ax.set_xlim(conc[0] / 1.6, conc[0] * 1.6)
        panel_ends.append((ax, ends))
    handles = [matplotlib.lines.Line2D([], [], color=SERIES[i], marker=MARKERS[i], linewidth=2, markersize=5,
                                       markeredgecolor=SURFACE)
               for i in range(len(keys))]
    names = [f"{k[0]} · {k[1]}" if multi_run else k[1] for k in keys]
    fig.legend(handles, names, loc="upper left", bbox_to_anchor=(0.01, 0.955), ncol=min(len(keys), 4),
               frameon=False, fontsize=9, labelcolor=INK_2)
    runs = sorted(df["run"].unique())
    fig.suptitle(f"{family}: метрики по concurrency" + ("" if multi_run else f" — {runs[0]}"),
                 x=0.01, y=0.995, ha="left", fontsize=12, color=INK)
    fig.text(0.99, 0.005, "ось X — concurrency (реплик в полёте); статистики по успешным репликам",
             ha="right", fontsize=8, color=MUTED)
    fig.tight_layout(rect=(0, 0.01, 1, 0.92))
    if direct:
        for ax, ends in panel_ends:
            reserve_label_room(fig, ax, ends)
        for ax, ends in panel_ends:
            place_end_labels(fig, ax, ends)
    fig.savefig(out, dpi=dpi, facecolor=SURFACE)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description="Plots + summary.csv for tts-load-bench records")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--runs", nargs="+", action="extend", help="run folders (<run>/run.jsonl) or jsonl files")
    src.add_argument("--reports-dir", help="folder of run folders, e.g. artifacts/records")
    ap.add_argument("--only", nargs="+", default=None, help="profile families to plot (e.g. dialog fixed)")
    ap.add_argument("--labels", default=None, help='JSON {"<run folder name>": "display name"}')
    ap.add_argument("--out-dir", default="./plots")
    ap.add_argument("--dpi", type=int, default=130)
    args = ap.parse_args()

    files = find_jsonl(args.runs or [args.reports_dir])
    labels = json.loads(Path(args.labels).read_text(encoding="utf-8")) if args.labels else {}
    rows = []
    for f in files:
        label = labels.get(run_label(f), run_label(f))
        for line in f.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rows.append(flatten(json.loads(line), label))
    df = pd.DataFrame(rows)
    for col in ("pipeline_depth", "target_chars", "concurrency", "turns", "server_extra_splits"):
        df[col] = df[col].astype("Int64")
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "summary.csv", index=False)
    print(f"{len(files)} run(s), {len(df)} profiles -> {out / 'summary.csv'}")

    families = [f for f in dict.fromkeys(df["family"]) if not args.only or f in args.only]
    multi_run = df["run"].nunique() > 1
    for family in tqdm(families, desc="figures", unit="fig", file=sys.stdout):
        plot_family(df[df["family"] == family], family, out / f"{family}.png", args.dpi, multi_run)
    print(f"figures: {', '.join(str(out / (f + '.png')) for f in families)}")


if __name__ == "__main__":
    main()
