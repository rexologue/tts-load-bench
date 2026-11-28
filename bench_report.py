#!/usr/bin/env python3
"""
Plots, a summary table and a Confluence-ready page for tts-load-bench records.

  python bench_report.py --runs artifacts/records/<run> --out-dir artifacts/records/<run>/report --html --confluence
  python bench_report.py --reports-dir artifacts/records --only dialog --out-dir plots/all

Input: run folders (<run>/run.jsonl) or *.jsonl files. Output in --out-dir:
  summary.csv                    one row per profile of every run (the table view of every plot)
  <family>/overview.png          the main metrics at p95 on one sheet (fixed, dialog, ...)
  <family>/<metric>.png          one figure per metric: p50 / p95 / p99 / mean vs concurrency (--percentiles),
                                 one line per variant (transport / pipeline depth / text length), per run when several
  confluence_report.html         --html: one page, navigation table, plain-language help next to every figure
  confluence_storage.xml         --confluence: the same page in Confluence storage format + html_assets/*.png;
                                 publish with confluence_publish.py
"""

from __future__ import annotations

import argparse
import base64
import html
import json
import math
import shutil
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.lines as mlines
    import matplotlib.patheffects as mpe
    import matplotlib.pyplot as plt
    import matplotlib.text as mtext
    import matplotlib.ticker as mticker
    import pandas as pd
    from tqdm import tqdm
except ImportError as exc:  # pragma: no cover
    raise SystemExit("bench_report.py needs pandas, matplotlib, tqdm: pip install -r requirements.txt") from exc

###############################################################################
# Style
###############################################################################

# Categorical slots in fixed order (validated: light surface, 6 slots; 3 of them < 3:1 contrast, hence a marker
# shape per series, a legend on every figure, direct labels and summary.csv as the table view).
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
MARKERS = ["o", "s", "D", "^", "v", "P", "X", "h"]
SURFACE, INK, INK_2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
LABEL_SIZE, LABEL_OFFSET_PT = 7.5, 6

###############################################################################
# What is plotted
###############################################################################

PCT_TITLE = {
    "p50": "p50 — медиана, обычный случай",
    "p90": "p90 — 1 из 10 хуже",
    "p95": "p95 — 1 из 20 хуже",
    "p99": "p99 — 1 из 100 хуже",
    "mean": "среднее",
    "max": "максимум",
    "min": "минимум",
}

# kind -> spec. "dist": one panel per percentile of recorder.<base>; "scalar": fixed panels
# (column, title, format, reference). Formats: time (seconds, unit picked per figure), x (plain ratio),
# pct (share 0..1), pct100 (percent 0..100), num. Reference: None | ("y", value) | "diagonal" (y = concurrency).
METRICS: Dict[str, Dict[str, Any]] = {
    "overview": {
        "short": "обзор", "full": "Обзор (p95)", "type": "scalar",
        "panels": [
            ("recorder.ttfa_sec.p95", "Первый звук реплики p95", "time", None),
            ("recorder.playback_start_sec.p95", "Старт воспроизведения p95", "time", None),
            ("recorder.segment_ttfa_sec.p95", "Первый звук сегмента p95", "time", None),
            ("recorder.segment_rtf.p95", "RTF сегмента p95 (< 1 — быстрее реального времени)", "x", ("y", 1.0)),
            ("recorder.playback.turns_with_stall_rate", "Реплики с запинкой", "pct", None),
            ("recorder.e2e_sec.p95", "Реплика целиком (E2E) p95", "time", None),
            ("recorder.throughput.audio_sec_per_sec", "Секунд речи в секунду (пунктир = concurrency)", "num",
             "diagonal"),
            ("recorder.turns.success_rate", "Успешные реплики", "pct", None),
        ],
    },
    "ttfa": {"short": "TTFA", "full": "Первый звук реплики (TTFA)", "type": "dist",
             "base": "recorder.ttfa_sec", "fmt": "time"},
    "playback_start": {"short": "старт", "full": "Старт воспроизведения", "type": "dist",
                       "base": "recorder.playback_start_sec", "fmt": "time"},
    "e2e": {"short": "E2E", "full": "Реплика целиком (E2E)", "type": "dist",
            "base": "recorder.e2e_sec", "fmt": "time"},
    "segment_ttfa": {"short": "TTFA сегм.", "full": "Первый звук сегмента", "type": "dist",
                     "base": "recorder.segment_ttfa_sec", "fmt": "time"},
    "segment_e2e": {"short": "E2E сегм.", "full": "Сегмент целиком", "type": "dist",
                    "base": "recorder.segment_e2e_sec", "fmt": "time"},
    "rtf": {"short": "RTF", "full": "Скорость генерации (RTF)", "type": "dist",
            "base": "recorder.segment_rtf", "fmt": "x", "ref": ("y", 1.0)},
    "gap": {"short": "паузы", "full": "Пауза между сегментами", "type": "dist",
            "base": "recorder.inter_segment_gap_sec", "fmt": "time"},
    "stalls": {
        "short": "запинки", "full": "Запинки плеера", "type": "scalar",
        "panels": [
            ("recorder.playback.turns_with_stall_rate", "Доля реплик хотя бы с одной запинкой", "pct", None),
            ("recorder.playback.stall_sec.mean", "Тишина из-за запинок на реплику, среднее", "time", None),
            ("recorder.playback.stall_sec.p95", "Тишина из-за запинок на реплику, p95", "time", None),
            ("recorder.playback.stall_count.p95", "Число запинок на реплику, p95", "num", None),
        ],
    },
    "throughput": {
        "short": "с/с", "full": "Пропускная способность", "type": "scalar",
        "panels": [
            ("recorder.throughput.audio_sec_per_sec", "Секунд речи в секунду (пунктир = concurrency)", "num",
             "diagonal"),
            ("recorder.throughput.turns_per_sec", "Реплик в секунду", "num", None),
            ("recorder.throughput.segments_per_sec", "Сегментов в секунду", "num", None),
            ("recorder.throughput.chars_per_sec", "Символов текста в секунду", "num", None),
        ],
    },
    "reliability": {
        "short": "надёжн.", "full": "Надёжность", "type": "scalar",
        "panels": [
            ("recorder.turns.success_rate", "Успешные реплики", "pct", None),
            ("recorder.turns.error", "Реплик с ошибкой", "num", None),
            ("_finish_length_rate", "Сегменты, упёршиеся в лимит длины (только http)", "pct", None),
            ("recorder.segments.server_extra_splits", "Лишние сегменты от нарезки сервера (ws)", "num", None),
        ],
    },
    "gpu": {
        "short": "GPU", "full": "GPU", "type": "scalar",
        "panels": [
            ("_gpu.util_pct.p50", "Загрузка вычислителей, % (p50)", "pct100", None),
            ("_gpu.mem_bw_util_pct.p50", "Загрузка шины памяти, % (p50)", "pct100", None),
            ("_gpu.power_w.p50", "Мощность, Вт (p50)", "num", None),
            ("_gpu.mem_used_gb.max", "Занятая память, ГБ (максимум)", "num", None),
        ],
    },
}
KIND_ORDER = list(METRICS)

SECTION_TITLES = {"fixed": "Фиксированный текст (fixed)", "dialog": "Диалоги (dialog)"}

###############################################################################
# Plain-language help: shown on the HTML / Confluence page (the README says the same)
###############################################################################

SECTION_HELP = {
    "fixed": [
        "Каждая реплика — один кусок текста примерно заданной длины: 50, 150 или 300 символов, без нарезки на "
        "предложения, отправка по HTTP. Это лабораторный профиль: он показывает, как длина текста влияет на задержку "
        "и скорость. Линии на графиках — длина текста.",
    ],
    "dialog": [
        "Настоящие реплики из диалогов, как на проде. Длинная реплика режется на предложения-сегменты "
        "(30–250 символов); реплики длиннее 400 символов (≈ 30 с речи) в выборку не берутся. На одном concurrency все "
        "варианты получают одни и те же реплики. Линии — способ доставки:",
        ["ws — одно WebSocket-соединение на реплику; сервер сам режет текст по . ! ? и синтезирует предложения по "
         "очереди. Нагрузка на сервер = concurrency.",
         "http d1 — каждое предложение отдельным HTTP-запросом; следующее уходит, когда пришёл весь звук предыдущего. "
         "Нагрузка = concurrency.",
         "http d2 — то же, но следующее предложение уходит сразу, пока генерируется текущее (2 запроса на реплику "
         "одновременно). Меньше пауз между предложениями, но нагрузка = 2 × concurrency."],
    ],
}

METRIC_HELP: Dict[str, Tuple[str, str]] = {   # kind -> (что это, как читать)
    "overview": (
        "Главные метрики на одном листе, по худшим 5% случаев (p95).",
        "Для быстрого взгляда. Подробности и другие перцентили — в графиках по каждой метрике.",
    ),
    "ttfa": (
        "Сколько клиент ждёт первый кусочек звука после того, как отправил реплику. Аналог TTFT у LLM: как быстро "
        "бот начинает говорить.",
        "Меньше — лучше, это главная метрика отзывчивости. Пока TTFA почти не растёт с concurrency, сервер "
        "справляется; резкий рост значит, что запросы стоят в очереди.",
    ),
    "playback_start": (
        "Когда пользователь на самом деле услышал бы звук: первый кусочек плюс время, пока в плеере наберётся "
        "200 мс запаса (см. «Симуляция плеера»).",
        "Меньше — лучше. Обычно чуть больше TTFA. Если намного больше — звук идёт медленно и запас копится долго.",
    ),
    "e2e": (
        "Время от отправки реплики до последнего кусочка звука: вся реплика сгенерирована.",
        "Растёт с длиной реплики, поэтому само по себе не «хорошо» и не «плохо». Пользователь E2E не ждёт: звук "
        "играет, пока догенерируется остаток. Сравнивайте варианты между собой и смотрите RTF и запинки.",
    ),
    "segment_ttfa": (
        "То же, что TTFA, но для каждого предложения внутри реплики: сколько сервер «думал» до первого кусочка "
        "звука этого предложения. По HTTP отсчёт идёт от отправки запроса, по WS — с момента, когда сервер мог "
        "взяться за предложение (закончил предыдущее).",
        "Меньше — лучше. Показывает очередь на сервере и время на подготовку. Для первого предложения равно TTFA "
        "реплики.",
    ),
    "segment_e2e": (
        "Сколько генерировалось одно предложение: от старта (как в «Первый звук сегмента») до последнего кусочка "
        "его звука.",
        "Зависит от длины предложения. Сравнивайте варианты между собой; рост с concurrency — замедление генерации.",
    ),
    "rtf": (
        "RTF (real-time factor) — во сколько раз генерация медленнее звучания: время генерации предложения, "
        "делённое на длительность его звука. RTF 0.5 — секунда речи готова за полсекунды.",
        "Меньше 1 — звук приходит быстрее, чем играется: есть запас. Около 1 — впритык. Больше 1 — сервер не "
        "успевает, и плеер начинает запинаться. Пунктир — граница 1.",
    ),
    "gap": (
        "Время между последним кусочком звука одного предложения и первым кусочком следующего. Только для "
        "dialog: в fixed одно предложение на реплику. Может быть меньше нуля: в http d2 следующее предложение "
        "начинает приходить, пока ещё идёт предыдущее.",
        "Меньше — лучше. Пауза не слышна, если плеер успел накопить звук впрок; слышимая её часть попадает в "
        "«Запинки».",
    ),
    "stalls": (
        "Результат симуляции плеера: были ли посреди реплики моменты тишины, потому что следующий кусочек звука "
        "ещё не пришёл. Панели: доля реплик хотя бы с одной запинкой; сколько тишины на реплику в среднем и у "
        "худших 5% реплик; сколько раз звук прерывался у худших 5%.",
        "Ноль — идеально, звук без пауз. Это главный признак того, что для живого разговора сервер уже перегружен, "
        "даже если TTFA ещё приличный.",
    ),
    "throughput": (
        "Сколько работы сервер делает всего, по всем потокам: секунд речи, реплик, предложений и символов текста "
        "в секунду.",
        "Больше — лучше. Пунктир на первой панели — «каждый поток получает звук в реальном времени» (секунд речи "
        "в секунду = concurrency). Пока линия выше пунктира, сервер успевает за всеми; ниже — потоки получают звук "
        "медленнее, чем он звучит.",
    ),
    "reliability": (
        "Доля реплик без ошибок и число ошибок; доля предложений, упёршихся в лимит длины (max_new_tokens: звук "
        "мог оборваться или модель «убежала» в тишину; считается только по http); сколько лишних предложений "
        "нарезал сервер по WS (он сам режет текст по . ! ?).",
        "Успешных — 100%, ошибок и упёршихся в лимит — 0. Лишние предложения WS — не ошибка, но каждое — отдельная "
        "генерация со своей задержкой первого звука.",
    ),
    "gpu": (
        "Справочно, что происходило с видеокартой (NVML, замер каждые 200 мс): загрузка вычислителей (доля "
        "времени, когда на карте шёл хоть какой-то расчёт), загрузка шины памяти, мощность, занятая память.",
        "Насыщение по этим панелям не видно: «загрузка вычислителей» у TTS около 90% уже при малой нагрузке — "
        "карта почти всё время чем-то занята. Упор в карту показывают TTFA, RTF и запинки. Память занимается "
        "заранее (KV-кэш) и от нагрузки почти не меняется.",
    ),
}

HOWTO: List[Tuple[str, List[Any]]] = [   # (subheading, paragraphs; a list inside = bullet list)
    ("Что делает тест", [
        "Тест изображает N клиентов, которые одновременно разговаривают с сервером синтеза речи. N — это "
        "concurrency, ось X на всех графиках («потоков»). Каждый клиент берёт реплику, отправляет её на синтез, "
        "получает звук потоком — маленькими кусочками, пока остальное ещё генерируется, — и, как только пришёл "
        "последний кусочек, сразу берёт следующую реплику. Так на сервере всё время ровно N реплик в работе. "
        "Ось X логарифмическая: 1, 4, 8, 16, …",
        "Реплика — всё, что персонаж говорит за один ход диалога. Длинная реплика режется на предложения "
        "(сегменты), как на проде; сервер синтезирует их по очереди, клиент склеивает звук. Поэтому метрики есть "
        "двух видов: на реплику (что слышит пользователь) и на сегмент (как работает сервер).",
    ]),
    ("Перцентили: p50, p95, p99, среднее", [
        "У каждой метрики сотни замеров, и на графике не одно число, а несколько срезов:",
        ["p50 (медиана) — половина случаев лучше, половина хуже. Это «обычный» опыт.",
         "p95 — 95% случаев не хуже этого значения, то есть хуже только 1 из 20. Такое пользователь замечает "
         "регулярно.",
         "p99 — хуже только 1 из 100. Редкие худшие случаи; на малых выборках шумит.",
         "среднее — его сильно тянут вверх редкие очень плохие значения, поэтому смотрите вместе с медианой."],
        "Если p50 хороший, а p95/p99 плохие — «в среднем всё нормально», но каждый двадцатый ответ тормозит.",
    ]),
    ("Симуляция плеера (откуда берутся запинки)", [
        "Тест не проигрывает звук вслух. По времени прихода каждого кусочка он считает, что услышал бы человек, "
        "если бы клиент сразу проигрывал присланное:",
        ["Плеер ждёт, пока соберётся 200 мс звука подряд (небольшой запас, как буферизация у видео), и начинает "
         "играть. Этот момент — «старт воспроизведения».",
         "Дальше он играет кусочки по порядку, с обычной скоростью речи.",
         "Если пора играть следующий кусочек, а он ещё не пришёл, — посреди фразы тишина. Это запинка (stall). "
         "Когда кусочек приходит, звук продолжается с того же места.",
         "Паузы короче 10 мс не считаются — их не слышно."],
        "Пример: сервер выдаёт 1 с речи за 1.3 с (RTF 1.3). Плеер проигрывает быстрее, чем получает: запас 200 мс "
        "быстро кончается, и дальше звук всё время прерывается. При RTF 0.5 звук приходит вдвое быстрее, чем "
        "играется, — запинок нет.",
    ]),
    ("Что считать хорошим", [
        ["Первый звук и старт воспроизведения маленькие и почти не растут с concurrency.",
         "Запинок 0%: звук идёт без пауз.",
         "RTF меньше 1 с запасом, линия пропускной способности выше пунктира.",
         "Успешных реплик 100%."],
        "Пропускная способность важна для стоимости, но учитывать её стоит только на тех concurrency, где запинок "
        "ещё нет.",
    ]),
]

###############################################################################
# Loading
###############################################################################


def flatten_dict(d: Dict[str, Any], prefix: str = "") -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for k, v in d.items():
        name = f"{prefix}.{k}" if prefix else str(k)
        if isinstance(v, dict):
            out.update(flatten_dict(v, name))
        else:
            out[name] = v
    return out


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


def load_row(rec: Dict[str, Any], run: str, run_idx: int) -> Dict[str, Any]:
    m = rec.get("meta", {})
    row = flatten_dict({k: v for k, v in rec.items() if k != "gpu"})
    devs = (rec.get("gpu") or {}).get("devices") or []
    if devs:
        dev = devs[0]
        row.update(flatten_dict({k: v for k, v in dev.items() if isinstance(v, dict)}, "_gpu"))
        mx = (dev.get("mem_used_mb") or {}).get("max")
        row["_gpu.mem_used_gb.max"] = mx / 1024 if mx is not None else None
    finish = (rec.get("recorder") or {}).get("finish_reasons") or {}
    row["_finish_length_rate"] = finish.get("length", 0) / sum(finish.values()) if finish else None
    row.update({
        "run": run, "run_idx": run_idx,
        "family": (m.get("profile") or {}).get("base_name") or m.get("run_name"),
        "variant": variant(m),
        "_order": (run_idx, m.get("target_chars") or 0, str(m.get("transport")), m.get("pipeline_depth") or 0),
    })
    return row


SUMMARY_COLUMNS = {   # summary.csv column -> record column
    "profile": "meta.run_name", "mode": "meta.mode", "transport": "meta.transport",
    "pipeline_depth": "meta.pipeline_depth", "target_chars": "meta.target_chars", "concurrency": "meta.concurrency",
    "turns": "recorder.turns.total", "success_rate": "recorder.turns.success_rate",
    "ttfa_p50": "recorder.ttfa_sec.p50", "ttfa_p95": "recorder.ttfa_sec.p95", "ttfa_p99": "recorder.ttfa_sec.p99",
    "playback_start_p50": "recorder.playback_start_sec.p50", "playback_start_p95": "recorder.playback_start_sec.p95",
    "e2e_p50": "recorder.e2e_sec.p50", "e2e_p95": "recorder.e2e_sec.p95",
    "segment_ttfa_p50": "recorder.segment_ttfa_sec.p50", "segment_ttfa_p95": "recorder.segment_ttfa_sec.p95",
    "segment_ttfa_p99": "recorder.segment_ttfa_sec.p99", "segment_e2e_p95": "recorder.segment_e2e_sec.p95",
    "segment_rtf_p50": "recorder.segment_rtf.p50", "segment_rtf_p95": "recorder.segment_rtf.p95",
    "stall_turns_rate": "recorder.playback.turns_with_stall_rate", "stall_sec_p95": "recorder.playback.stall_sec.p95",
    "inter_segment_gap_p95": "recorder.inter_segment_gap_sec.p95",
    "audio_sec_per_sec": "recorder.throughput.audio_sec_per_sec", "turns_per_sec": "recorder.throughput.turns_per_sec",
    "finish_length_rate": "_finish_length_rate", "server_extra_splits": "recorder.segments.server_extra_splits",
    "gpu_util_p50": "_gpu.util_pct.p50", "gpu_mem_max_mb": "_gpu.mem_used_mb.max", "duration_sec": "meta.duration_sec",
}


def build_summary(df: pd.DataFrame) -> pd.DataFrame:
    cols = {"run": "run", "family": "family", "variant": "variant"}
    cols.update({src: dst for dst, src in SUMMARY_COLUMNS.items() if src in df.columns})
    out = df[list(cols)].rename(columns=cols).copy()
    for c in ("pipeline_depth", "target_chars", "concurrency", "turns", "server_extra_splits"):
        if c in out.columns:
            out[c] = pd.to_numeric(out[c], errors="coerce").astype("Int64")
    return out

###############################################################################
# Value labels (--annotate), ported from llm-load-bench: ~3 significant digits, halo, per-x stacking, thinning
###############################################################################


class ValueLabels:
    def __init__(self, enabled: bool, fontsize: float = 7, max_labels: int = 12) -> None:
        self.enabled, self.fontsize, self.max_labels = bool(enabled), float(fontsize), int(max_labels)

    def __bool__(self) -> bool:
        return self.enabled


def fmt_value(v: float, sig: int = 3) -> str:
    if v is None or not math.isfinite(v):
        return ""
    a = abs(v)
    if a == 0:
        return "0"
    if a >= 1000:
        return f"{v:,.0f}".replace(",", " ")
    if a < 0.001:
        return f"{v:.1e}"
    decimals = max(0, sig - int(math.floor(math.log10(a))) - 1)
    s = f"{v:.{decimals}f}"
    return s.rstrip("0").rstrip(".") if "." in s else s


def fmt_for(fmt: str) -> Callable[[float], str]:
    if fmt == "pct":
        return lambda v: f"{v * 100:.0f}%" if v * 100 >= 10 or v == 0 else f"{v * 100:.1f}%"
    if fmt == "pct100":
        return lambda v: f"{v:.0f}%"
    return fmt_value


def label_indices(n: int, max_labels: int) -> List[int]:
    if max_labels <= 0 or n <= max_labels:
        return list(range(n))
    step = math.ceil(n / max_labels)
    idx = list(range(0, n, step))
    return idx if n - 1 in idx else idx + [n - 1]


def place_value_labels(ax, points: List[Tuple[str, List[float], List[float]]], fmt: str, cfg: ValueLabels) -> None:
    """Number above every point; series that agree on a value print it once; stacks at one x pushed apart.
    Runs after the layout is final (offsets come from the live data->pixel transform)."""
    if not cfg:
        return
    to_text = fmt_for(fmt)
    groups: Dict[float, Dict[str, Tuple[float, str]]] = {}   # x -> text -> (y, color); shared value -> neutral ink
    for color, xs, ys in points:
        for i in label_indices(len(xs), cfg.max_labels):
            text = to_text(ys[i])
            if text:
                g = groups.setdefault(xs[i], {})
                g[text] = (ys[i], INK_2) if text in g else (ys[i], color)
    if not groups:
        return
    fig = ax.figure
    to_pt = 72.0 / fig.dpi
    gap, step = cfg.fontsize * 1.1, cfg.fontsize * 1.45
    y0, y1 = ax.get_ylim()
    ax_h = ax.get_window_extent().height
    if y1 > y0 and ax_h > 0 and fmt not in ("pct", "pct100"):
        need_px = (gap + step * max(len(g) for g in groups.values())) / to_pt
        ax.set_ylim(y0, y1 + (y1 - y0) * need_px / ax_h)
    inv = ax.transAxes.inverted()
    halo = max(2.6, cfg.fontsize * 0.42)
    for x, by_text in groups.items():
        items = sorted(by_text.items(), key=lambda kv: kv[1][0])
        placed: List[float] = []
        for text, (y, color) in items:
            y_pt = ax.transData.transform((x, y))[1] * to_pt
            want = y_pt + gap if not placed else max(y_pt + gap, placed[-1] + step)
            placed.append(want)
            fx = inv.transform(ax.transData.transform((x, y)))[0]
            ha, dx = ("left", 2.0) if fx < 0.05 else (("right", -2.0) if fx > 0.95 else ("center", 0.0))
            ax.annotate(text, (x, y), xytext=(dx, want - y_pt), textcoords="offset points", ha=ha, va="bottom",
                        fontsize=cfg.fontsize, color=color, zorder=6, annotation_clip=False,
                        path_effects=[mpe.withStroke(linewidth=halo, foreground=SURFACE)])

###############################################################################
# Plotting
###############################################################################


def time_unit(values: List[float]) -> Tuple[str, float]:
    mx = max((abs(v) for v in values), default=0.0)
    if mx <= 2.0:
        return "мс", 1000.0
    if mx <= 300.0:
        return "с", 1.0
    return "мин", 1.0 / 60.0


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


def finish_y(ax, values: List[float], ref: Any, fmt: str) -> None:
    """Y range after the data is drawn (fixing it earlier freezes autoscale and clips lines)."""
    if fmt in ("pct", "pct100"):
        full = 1.0 if fmt == "pct" else 100.0
        mx = max(values + [0.0])
        if mx > 0.3 * full or mx == 0:      # the whole 0-100% scale, unless every value is small
            ax.set_ylim(0, full * 1.08)
            ax.set_yticks([full * f for f in (0, 0.25, 0.5, 0.75, 1.0)])
        else:                               # e.g. 2-3% of segments hit the length cap: zoom in
            ax.set_ylim(0, mx * 1.3)
        ax.yaxis.set_major_formatter(mticker.PercentFormatter(full, decimals=0 if mx > 0.05 * full else 1))
        return
    top = max(values + [ref[1] if isinstance(ref, tuple) else 0])
    bottom = min(values + [0.0])
    if top - bottom < 1e-9:                 # all zeros (no errors): a plain 0..1 axis, not 1e-9
        ax.set_ylim(0, 1)
        ax.set_yticks([0, 1])
        return
    pad = (top - bottom) * 0.12
    ax.set_ylim(bottom - (pad if bottom < 0 else 0), top + pad)


def reserve_label_room(fig, ax, ends: List[Tuple[float, float, str]]) -> None:
    """Widen the log2 x range to the right so the longest end-of-line label fits inside the panel."""
    if not ends:
        return
    renderer = fig.canvas.get_renderer()
    widest = 0.0
    for *_, text in ends:
        t = mtext.Text(text=text, fontsize=LABEL_SIZE)
        t.set_figure(fig)
        widest = max(widest, t.get_window_extent(renderer).width)
    need_px = widest + (LABEL_OFFSET_PT + 4) * fig.dpi / 72.0
    frac = min(need_px / ax.get_window_extent(renderer).width, 0.45)
    x0, x1 = ax.get_xlim()
    ax.set_xlim(x0, x0 * 2 ** (math.log2(x1 / x0) / (1 - frac)))


def place_end_labels(fig, ax, ends: List[Tuple[float, float, str]], min_gap_pt: float = 10.0) -> None:
    """Series names at line ends, pushed apart vertically; a stack rising above the panel is moved into it."""
    if not ends:
        return
    to_pt = 72.0 / fig.dpi
    pts = sorted(((ax.transData.transform((x, y))[1] * to_pt, x, y, t) for x, y, t in ends))
    placed: List[float] = []
    for y_pt, *_ in pts:
        placed.append(y_pt if not placed else max(y_pt, placed[-1] + min_gap_pt))
    overflow = placed[-1] - ax.get_window_extent().y1 * to_pt
    if overflow > 0:
        placed = [p - overflow for p in placed]
    for (y_pt, x, y, text), target in zip(pts, placed):
        ax.annotate(text, (x, y), xytext=(LABEL_OFFSET_PT, target - y_pt), textcoords="offset points",
                    fontsize=LABEL_SIZE, color=INK_2, va="center", annotation_clip=False)


def series_points(frames: Dict[str, pd.DataFrame], col: str, mult: float = 1.0):
    """key -> (xs, ys) of one column, sorted by concurrency, NaN dropped."""
    out = {}
    for key, s in frames.items():
        if col not in s.columns:
            continue
        sub = pd.DataFrame({"x": pd.to_numeric(s["meta.concurrency"], errors="coerce"),
                            "y": pd.to_numeric(s[col], errors="coerce") * mult}).dropna().sort_values("x")
        if not sub.empty:
            out[key] = (sub["x"].tolist(), sub["y"].tolist())
    return out


def render_figure(frames: Dict[str, pd.DataFrame], panels: List[Dict[str, Any]], conc: List[int], title: str,
                  footer: str, out: Path, dpi: int, labels: ValueLabels, direct: bool) -> bool:
    """panels: [{"title", "col", "fmt", "ref", "mult"}]. False (nothing written) when no panel has data."""
    data = [series_points(frames, p["col"], p.get("mult", 1.0)) for p in panels]
    if not any(data):
        return False
    keys = list(frames)
    n = len(panels)
    ncols = 4 if n > 4 else (2 if n > 1 else 1)
    nrows = math.ceil(n / ncols)
    pw, ph = (4.3, 3.5) if ncols == 4 else (7.0, 3.7)
    fig_w, fig_h = pw * ncols, ph * nrows + 1.0
    fig, axes = plt.subplots(nrows, ncols, figsize=(fig_w, fig_h), facecolor=SURFACE, squeeze=False)
    jobs = []
    for ax, p, pts in zip(axes.flat, panels, data):
        style_axes(ax, p["title"], conc)
        ref = p.get("ref")
        if not pts:
            ax.set_ylim(0, 1)
            ax.set_yticks([])
            ax.text(0.5, 0.5, "нет данных в этой серии", transform=ax.transAxes, ha="center", va="center",
                    fontsize=9, color=MUTED)
            continue
        values: List[float] = []
        ends = []
        for key, (xs, ys) in pts.items():
            i = keys.index(key)
            ax.plot(xs, ys, color=SERIES[i], linewidth=2, marker=MARKERS[i], markersize=5, zorder=3,
                    markeredgecolor=SURFACE, markeredgewidth=1.5, solid_capstyle="round")
            values += ys
            ends.append((xs[-1], ys[-1], key))
        if ref == "diagonal":
            top = max(values)
            ax.plot(conc, conc, linestyle=(0, (3, 3)), color=MUTED, linewidth=1, zorder=2)
            values += [float(c) for c in conc if c <= top * 1.05]
        elif isinstance(ref, tuple):
            ax.axhline(ref[1], linestyle=(0, (3, 3)), color=MUTED, linewidth=1, zorder=2)
        finish_y(ax, values, ref, p["fmt"])
        if len(conc) == 1:
            ax.set_xlim(conc[0] / 1.6, conc[0] * 1.6)
        jobs.append((ax, ends, [(SERIES[keys.index(k)], xs, ys) for k, (xs, ys) in pts.items()], p["fmt"]))
    for ax in list(axes.flat)[n:]:
        ax.axis("off")

    handles = [mlines.Line2D([], [], color=SERIES[i], marker=MARKERS[i], linewidth=2, markersize=5,
                             markeredgecolor=SURFACE) for i in range(len(keys))]
    fig.text(0.01, 1 - 0.12 / fig_h, title, ha="left", va="top", fontsize=12.5, color=INK)   # not suptitle:
    # tight_layout reserves room for a suptitle on top of the rect below, which left an empty band
    fig.legend(handles, keys, loc="upper left", bbox_to_anchor=(0.01, 1 - 0.45 / fig_h), ncol=min(len(keys), 4),
               frameon=False, fontsize=9, labelcolor=INK_2)
    fig.text(0.99, 0.008, footer, ha="right", va="bottom", fontsize=8, color=MUTED)
    fig.tight_layout(rect=(0, 0.25 / fig_h, 1, 1 - 0.75 / fig_h))
    if direct and not labels:
        for ax, ends, *_ in jobs:
            reserve_label_room(fig, ax, ends)
        for ax, ends, *_ in jobs:
            place_end_labels(fig, ax, ends)
    for ax, _, pts, fmt in jobs:
        place_value_labels(ax, pts, fmt, labels)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=dpi, facecolor=SURFACE)
    plt.close(fig)
    return True


def figure_panels(kind: str, frames: Dict[str, pd.DataFrame], percentiles: List[str]) -> List[Dict[str, Any]]:
    spec = METRICS[kind]
    if spec["type"] == "dist":
        cols = [f"{spec['base']}.{p}" for p in percentiles]
        panels = [{"col": c, "fmt": spec["fmt"], "ref": spec.get("ref"), "title": PCT_TITLE.get(p, p)}
                  for c, p in zip(cols, percentiles)]
    else:
        panels = [{"col": c, "title": t, "fmt": f, "ref": r} for c, t, f, r in spec["panels"]]
    times = [v for p in panels if p["fmt"] == "time"
             for s in frames.values() if p["col"] in s.columns
             for v in pd.to_numeric(s[p["col"]], errors="coerce").dropna().tolist()]
    if times:
        unit, mult = time_unit(times)
        for p in panels:
            if p["fmt"] == "time":
                p["mult"] = mult
                p["title"] += f", {unit}"
    return panels


def section_title(family: str) -> str:
    return SECTION_TITLES.get(family, family)


def entry(family: str, kind: str, path: Path) -> Dict[str, Any]:
    return {"family": family, "kind": kind, "anchor": f"{family}__{kind}", "path": path}

###############################################################################
# HTML / Confluence storage page (one builder, two dialects)
###############################################################################

esc = html.escape


class HtmlDialect:
    def __init__(self, out_dir: Path, img_mode: str) -> None:
        self.assets, self.img_mode = out_dir / "html_assets", img_mode

    def anchor(self, name: str) -> str:
        return f'<a id="{esc(name)}"></a>'

    def link(self, anchor: str, text: str) -> str:
        return f'<a href="#{esc(anchor)}">{esc(text)}</a>'

    def image(self, e: Dict[str, Any], alt: str) -> str:
        if self.img_mode == "embed":
            src = "data:image/png;base64," + base64.b64encode(e["path"].read_bytes()).decode("ascii")
        else:   # flat copy, referenced by basename (Confluence matches it to an attachment of that name)
            self.assets.mkdir(parents=True, exist_ok=True)
            src = f"{e['anchor']}.png"
            shutil.copyfile(e["path"], self.assets / src)
        return f'<p><img src="{src}" alt="{esc(alt)}"/></p>'


class StorageDialect:
    """Confluence Server/DC storage format: data-URI images are stripped there, so figures are page attachments
    (html_assets/, uploaded by confluence_publish.py) and in-page navigation uses the anchor macro."""

    def __init__(self, out_dir: Path, img_width: int = 1000) -> None:
        self.assets, self.width = out_dir / "html_assets", img_width

    def anchor(self, name: str) -> str:
        return (f'<p><ac:structured-macro ac:name="anchor"><ac:parameter ac:name="">{esc(name)}</ac:parameter>'
                f'</ac:structured-macro></p>')

    def link(self, anchor: str, text: str) -> str:
        return f'<ac:link ac:anchor="{esc(anchor)}"><ac:link-body>{esc(text)}</ac:link-body></ac:link>'

    def image(self, e: Dict[str, Any], alt: str) -> str:
        self.assets.mkdir(parents=True, exist_ok=True)
        fname = f"{e['anchor']}.png"
        shutil.copyfile(e["path"], self.assets / fname)
        return f'<p><ac:image ac:width="{self.width}"><ri:attachment ri:filename="{esc(fname)}"/></ac:image></p>'


def paragraphs(items: List[Any]) -> List[str]:
    out = []
    for it in items:
        if isinstance(it, list):
            out.append("<ul>" + "".join(f"<li>{esc(x)}</li>" for x in it) + "</ul>")
        else:
            out.append(f"<p>{esc(it)}</p>")
    return out


def stand_rows(df: pd.DataFrame) -> List[Tuple[str, List[Tuple[str, str]]]]:
    """Per run: (run, [(key, value)]) from meta.server.* plus time span, profiles and turns."""
    out = []
    for run, sub in df.sort_values("run_idx").groupby("run", sort=False):
        first = sub.iloc[0]
        rows = [(c.split(".", 2)[2], str(first[c])) for c in sub.columns
                if c.startswith("meta.server.") and isinstance(first[c], (str, int, float)) and str(first[c])]
        t0 = str(sub["meta.started_at"].min())[:16].replace("T", " ")
        t1 = str(sub["meta.ended_at"].max())[11:16]
        turns = int(pd.to_numeric(sub["recorder.turns.total"], errors="coerce").sum())
        ok = int(pd.to_numeric(sub["recorder.turns.success"], errors="coerce").sum())
        rows += [("прогон", f"{t0}–{t1} UTC, {len(sub)} профилей, {ok}/{turns} реплик успешно")]
        out.append((run, rows))
    return out


def build_page(entries: List[Dict[str, Any]], df: pd.DataFrame, title: str, d) -> str:
    families = list(dict.fromkeys(e["family"] for e in entries))
    kinds = [k for k in KIND_ORDER if any(e["kind"] == k for e in entries)]
    cell = {(e["family"], e["kind"]): e for e in entries}
    p: List[str] = [d.anchor("index"), f"<h1>{esc(title)}</h1>"]

    for run, rows in stand_rows(df):
        p.append(f"<p><strong>{esc(run)}</strong></p>")
        p.append("<table><tbody>" + "".join(f"<tr><th>{esc(k)}</th><td>{esc(v)}</td></tr>" for k, v in rows)
                 + "</tbody></table>")

    p.append("<h2>Графики</h2>")
    p.append(f"<p>Ссылка в таблице ведёт к графику, «(Обратно)» над графиком возвращает сюда. Что значат метрики "
             f"и как читать графики — в разделе {d.link('howto', 'Как читать отчёт')}; под каждым графиком — "
             f"короткое пояснение.</p>")
    p.append("<table><tbody><tr><th>Профиль</th>" + "".join(f"<th>{esc(METRICS[k]['full'])}</th>" for k in kinds)
             + "</tr>")
    for fam in families:
        tds = "".join(f"<td>{d.link(cell[(fam, k)]['anchor'], METRICS[k]['short'])}</td>" if (fam, k) in cell
                      else "<td></td>" for k in kinds)
        p.append(f"<tr><td>{d.link('sec__' + fam, section_title(fam))}</td>{tds}</tr>")
    p.append("</tbody></table>")

    p.append(d.anchor("howto"))
    p.append("<h2>Как читать отчёт</h2>")
    p.append(f"<p>{d.link('index', '(Обратно)')}</p>")
    for sub, items in HOWTO:
        p.append(f"<h3>{esc(sub)}</h3>")
        p += paragraphs(items)

    for fam in families:
        p.append(d.anchor("sec__" + fam))
        p.append(f"<h2>{esc(section_title(fam))}</h2>")
        p.append(f"<p>{d.link('index', '(Обратно)')}</p>")
        p += paragraphs(SECTION_HELP.get(fam, []))
        for k in kinds:
            e = cell.get((fam, k))
            if not e:
                continue
            what, read = METRIC_HELP.get(k, ("", ""))
            heading = f"{section_title(fam)} · {METRICS[k]['full']}"
            p.append(d.anchor(e["anchor"]))
            p.append(f"<h3>{esc(heading)}</h3>")
            p.append(f"<p>{d.link('index', '(Обратно)')}</p>")
            if what:
                p.append(f"<p><strong>Что это.</strong> {esc(what)}</p>")
            if read:
                p.append(f"<p><strong>Как читать.</strong> {esc(read)}</p>")
            p.append(d.image(e, heading))
    return "\n".join(p)


HTML_STYLE = (
    "<style>"
    "#bench-report{font-family:-apple-system,Segoe UI,Roboto,sans-serif;color:#0b0b0b;max-width:1200px}"
    "#bench-report table{border-collapse:collapse;margin:8px 0 20px}"
    "#bench-report th,#bench-report td{border:1px solid #d6d5ce;padding:5px 10px;font-size:14px;text-align:left}"
    "#bench-report th{background:#f2f1ec}"
    "#bench-report h2{margin-top:32px}"
    "#bench-report img{max-width:100%;height:auto;border:1px solid #e1e0d9;border-radius:6px}"
    "#bench-report p,#bench-report li{line-height:1.5;max-width:900px}"
    "</style>"
)

###############################################################################
# Main
###############################################################################


def main() -> None:
    ap = argparse.ArgumentParser(description="Plots, summary.csv and a Confluence page for tts-load-bench records")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--runs", nargs="+", action="extend", help="run folders (<run>/run.jsonl) or jsonl files")
    src.add_argument("--reports-dir", help="folder of run folders, e.g. artifacts/records")
    ap.add_argument("--only", nargs="+", default=None, help="profile families to plot (e.g. dialog fixed)")
    ap.add_argument("--labels", default=None, help='JSON {"<run folder name>": "display name"}')
    ap.add_argument("--out-dir", default="./plots")
    ap.add_argument("--percentiles", nargs="+", default=["p50", "p95", "p99", "mean"],
                    help="panels of every per-metric figure (any of p50 p90 p95 p99 mean min max)")
    ap.add_argument("--annotate", action="store_true", help="print the value above every point")
    ap.add_argument("--annotate-fontsize", type=float, default=7)
    ap.add_argument("--annotate-max-labels", type=int, default=12,
                    help="per series and panel label at most this many points (both ends kept); 0 = all")
    ap.add_argument("--dpi", type=int, default=130)
    ap.add_argument("--html", action="store_true", help="also build one HTML page with navigation and help")
    ap.add_argument("--html-img", choices=["embed", "link"], default="embed",
                    help="embed = base64 inside the HTML; link = PNGs in html_assets/ referenced by file name")
    ap.add_argument("--html-name", default="confluence_report.html")
    ap.add_argument("--confluence", action="store_true",
                    help="also build Confluence storage XML + html_assets/*.png (for confluence_publish.py)")
    ap.add_argument("--confluence-name", default="confluence_storage.xml")
    ap.add_argument("--title", default=None, help="page title (default: the run name)")
    args = ap.parse_args()

    files = find_jsonl(args.runs or [args.reports_dir])
    names = json.loads(Path(args.labels).read_text(encoding="utf-8")) if args.labels else {}
    rows = []
    for i, f in enumerate(files):
        label = names.get(run_label(f), run_label(f))
        for line in f.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rows.append(load_row(json.loads(line), label, i))
    df = pd.DataFrame(rows)
    multi_run = df["run"].nunique() > 1
    df["series"] = (df["run"] + " · " + df["variant"]) if multi_run else df["variant"]
    out = Path(args.out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    build_summary(df).to_csv(out / "summary.csv", index=False)
    print(f"{len(files)} run(s), {len(df)} profiles -> {out / 'summary.csv'}")

    families = [f for f in dict.fromkeys(df["family"]) if not args.only or f in args.only]
    labels = ValueLabels(args.annotate, args.annotate_fontsize, args.annotate_max_labels)
    entries: List[Dict[str, Any]] = []
    runs = sorted(df["run"].unique())
    footer = ("ось X — concurrency (реплик в работе одновременно), логарифмическая; статистики по успешным репликам"
              + ("" if multi_run else f" · {runs[0]}"))
    with tqdm(total=len(families) * len(KIND_ORDER), desc="figures", unit="fig", file=sys.stdout,
              dynamic_ncols=True) as bar:
        for fam in families:
            sub = df[df["family"] == fam]
            firsts = sub.drop_duplicates("series")
            order = [s for _, s in sorted(zip(firsts["_order"], firsts["series"]))]
            if len(order) > len(SERIES):
                raise SystemExit(f"{fam}: {len(order)} series > {len(SERIES)}; narrow it with --runs / --only")
            frames = {k: sub[sub["series"] == k] for k in order}
            conc = sorted(int(c) for c in pd.to_numeric(sub["meta.concurrency"], errors="coerce").dropna().unique())
            direct = not multi_run and len(order) <= 4
            for kind in KIND_ORDER:
                bar.set_postfix_str(f"{fam}/{kind}")
                path = out / fam / f"{kind}.png"
                title = f"{section_title(fam)} · {METRICS[kind]['full']}"
                # overview: 8 narrow panels, numbers there would overprint; the per-metric figures carry them
                kind_labels = ValueLabels(False) if kind == "overview" else labels
                if render_figure(frames, figure_panels(kind, frames, args.percentiles), conc, title, footer,
                                 path, args.dpi, kind_labels, direct):
                    entries.append(entry(fam, kind, path))
                bar.update(1)
    print(f"{len(entries)} figures under {out}")

    title = args.title or ("Нагрузочный тест TTS · " + runs[0] if not multi_run else "Нагрузочный тест TTS")
    if args.html:
        body = build_page(entries, df, title, HtmlDialect(out, args.html_img))
        path = out / args.html_name
        path.write_text(f'<div id="bench-report">{HTML_STYLE}\n{body}\n</div>', encoding="utf-8")
        print(f"HTML: {path} (images: {args.html_img})")
    if args.confluence:
        path = out / args.confluence_name
        path.write_text(build_page(entries, df, title, StorageDialect(out)), encoding="utf-8")
        print(f"Confluence storage: {path} + {len(list((out / 'html_assets').glob('*.png')))} PNGs in "
              f"{out / 'html_assets'}")
        print(f"  publish: python confluence_publish.py --base-url <URL> --page-id <ID> --token <PAT> "
              f"--body {path} --assets {out / 'html_assets'}")


if __name__ == "__main__":
    main()
