#!/usr/bin/env python3
"""
Load benchmark for streaming TTS served by SGLang-Omni (Fish Audio S2-Pro, Drama 3 and friends).

Transports:
  http - POST /v1/audio/speech with stream=true, one request per text segment,
         optional pipelining (several segments of one turn in flight).
  ws   - /v1/audio/speech/stream, one WebSocket session per turn, segments sent
         as input.text + input.commit; the server synthesizes them sequentially.

Output schema per profile (one JSONL row):
{
  "meta":     {...},   what and how was run
  "recorder": {...},   client-side measurements (TTFA, RTF, stalls, throughput)
  "gpu":      {...}    NVML samples taken during the profile (sglang-omni has no /metrics)
}
"""

from __future__ import annotations

import argparse
import asyncio
import copy
import itertools
import json
import math
import random
import re
import subprocess
import sys
import threading
import time
import uuid
import zlib
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

try:
    import httpx
except ImportError as exc:  # pragma: no cover
    raise SystemExit("Missing dependency: httpx. Install with: pip install -r requirements.txt") from exc

try:
    import yaml
except ImportError as exc:  # pragma: no cover
    raise SystemExit("Missing dependency: PyYAML. Install with: pip install -r requirements.txt") from exc

try:
    import websockets
except ImportError as exc:  # pragma: no cover
    raise SystemExit("Missing dependency: websockets. Install with: pip install -r requirements.txt") from exc

try:
    from tqdm import tqdm
except ImportError as exc:  # pragma: no cover
    raise SystemExit("Missing dependency: tqdm. Install with: pip install -r requirements.txt") from exc


###############################################################################
# Small utilities
###############################################################################

AUDIO_SUFFIXES = {".wav": "audio/wav", ".mp3": "audio/mpeg", ".flac": "audio/flac", ".ogg": "audio/ogg"}
PCM_BYTES_PER_SAMPLE = 2  # server streams 16-bit mono PCM

# Mirrors sglang_omni/serve/speech_ws.py: the WS handler re-splits text on these characters.
SERVER_SENTENCE_BOUNDARIES = frozenset(".!?。！？")
SERVER_CLAUSE_BOUNDARIES = frozenset(".!?。！？,，;；")
# A WS session closes if more than this many client messages queue up during one generation.
SERVER_MAX_BUFFERED_MESSAGES = 16


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def load_yaml(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ValueError(f"Config must be a YAML object: {path}")
    return data


def write_jsonl(path: Path, obj: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(obj, ensure_ascii=False, separators=(",", ":")) + "\n")


def deep_merge(base: Optional[Dict[str, Any]], override: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    out = copy.deepcopy(base or {})
    if not override:
        return out
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def normalize_base_url(base_url: str) -> str:
    base_url = base_url.rstrip("/")
    if base_url.endswith("/v1"):
        base_url = base_url[:-3].rstrip("/")
    return base_url


def http_to_ws(base_url: str) -> str:
    if base_url.startswith("https://"):
        return "wss://" + base_url[len("https://"):]
    if base_url.startswith("http://"):
        return "ws://" + base_url[len("http://"):]
    return base_url


def as_list(x: Any) -> List[Any]:
    return x if isinstance(x, list) else [x]


def resolve_path(base: Path, raw: Optional[str]) -> Optional[Path]:
    if not raw:
        return None
    p = Path(raw).expanduser()
    return p if p.is_absolute() else (base / p).resolve()


def fmt_duration(sec: Optional[float]) -> str:
    if sec is None or not math.isfinite(sec):
        return "?"
    sec = int(round(sec))
    h, rem = divmod(sec, 3600)
    m, s = divmod(rem, 60)
    return f"{h}h{m:02d}m" if h else f"{m}m{s:02d}s"


def bench_revision() -> Dict[str, Any]:
    """Git commit of this bench (written to meta so a record says which code produced it)."""
    here = Path(__file__).resolve().parent
    try:
        sha = subprocess.run(["git", "-C", str(here), "rev-parse", "--short", "HEAD"],
                             capture_output=True, text=True, timeout=5).stdout.strip() or None
        dirty = bool(subprocess.run(["git", "-C", str(here), "status", "--porcelain", "--untracked-files=no"],
                                    capture_output=True, text=True, timeout=5).stdout.strip())
    except Exception:
        sha, dirty = None, None
    return {"commit": sha, "dirty": dirty if sha else None}


###############################################################################
# Statistics
###############################################################################


def percentile(sorted_values: List[float], q: float) -> Optional[float]:
    if not sorted_values:
        return None
    if len(sorted_values) == 1:
        return sorted_values[0]
    pos = q * (len(sorted_values) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return sorted_values[lo]
    frac = pos - lo
    return sorted_values[lo] * (1 - frac) + sorted_values[hi] * frac


def stat_block(values: Iterable[Any], round_digits: int = 6) -> Dict[str, Any]:
    vals = []
    for v in values:
        if v is None:
            continue
        fv = float(v)
        if math.isfinite(fv):
            vals.append(fv)
    if not vals:
        return {"count": 0, "min": None, "max": None, "mean": None, "p50": None, "p90": None, "p95": None, "p99": None}
    vals.sort()

    def r(x: Optional[float]) -> Optional[float]:
        return None if x is None else round(float(x), round_digits)

    return {
        "count": len(vals),
        "min": r(vals[0]),
        "max": r(vals[-1]),
        "mean": r(sum(vals) / len(vals)),
        "p50": r(percentile(vals, 0.50)),
        "p90": r(percentile(vals, 0.90)),
        "p95": r(percentile(vals, 0.95)),
        "p99": r(percentile(vals, 0.99)),
    }


###############################################################################
# Dialogues and voices
###############################################################################


def normalize_message(raw: Any) -> Optional[Dict[str, Any]]:
    if not isinstance(raw, dict):
        return None
    role = raw.get("role") or raw.get("speaker") or raw.get("from")
    content = raw.get("content", raw.get("text", raw.get("message", "")))
    if role in {"human", "customer", "client"}:
        role = "user"
    elif role in {"bot", "model", "ai", "agent"}:
        role = "assistant"
    if role not in {"system", "user", "assistant", "tool"}:
        return None
    if not isinstance(content, str):
        content = json.dumps(content, ensure_ascii=False)
    return {"role": role, "content": content}


def extract_messages_from_json(obj: Any) -> List[Dict[str, Any]]:
    if isinstance(obj, list):
        raw_messages = obj
    elif isinstance(obj, dict):
        for key in ("messages", "conversation", "turns", "dialog", "dialogue"):
            if isinstance(obj.get(key), list):
                raw_messages = obj[key]
                break
        else:
            raise ValueError("JSON must be a list of messages or contain messages/conversation/turns/dialog/dialogue")
    else:
        raise ValueError("messages JSON must be a list or object")
    return [m for m in (normalize_message(item) for item in raw_messages) if m is not None]


@dataclass
class Dialogue:
    path: Path
    messages: List[Dict[str, Any]]


def load_dialogues(path: Path) -> List[Dialogue]:
    if path.is_dir():
        files = sorted(path.glob("*.json"))
    elif path.is_file():
        files = [path]
    else:
        raise FileNotFoundError(f"messages_dir not found: {path}")
    out: List[Dialogue] = []
    for file in files:
        try:
            msgs = extract_messages_from_json(json.loads(file.read_text(encoding="utf-8")))
            if msgs:
                out.append(Dialogue(path=file, messages=msgs))
        except Exception as exc:
            print(f"[warn] skip {file}: {exc}", file=sys.stderr)
    if not out:
        raise ValueError(f"No dialogues loaded from {path}")
    return out


@dataclass
class Voice:
    name: str
    audio_path: Optional[Path] = None
    ref_text: Optional[str] = None


def load_voices(cfg: Dict[str, Any], config_dir: Path) -> List[Voice]:
    """voices_dir: pairs name.wav + name.txt. voice_names: already registered voices, used as-is."""
    voices: List[Voice] = []
    prefix = str(cfg.get("voice_prefix", ""))
    voices_dir = resolve_path(config_dir, cfg.get("voices_dir"))
    if voices_dir is not None:
        if not voices_dir.is_dir():
            raise FileNotFoundError(f"voices_dir not found: {voices_dir}")
        audio_files = sorted(
            p for p in voices_dir.iterdir()
            if p.is_file() and p.suffix.lower() in AUDIO_SUFFIXES and not p.name.startswith(".")
        )
        allow_missing = bool(cfg.get("allow_missing_ref_text", False))
        for audio in audio_files:
            txt = audio.with_suffix(".txt")
            ref_text: Optional[str] = None
            if txt.is_file():
                ref_text = txt.read_text(encoding="utf-8").strip() or None
            if ref_text is None and not allow_missing:
                raise ValueError(
                    f"Voice {audio.name} has no transcript {txt.name}. Fish S2 clones much better with it; "
                    f"set allow_missing_ref_text: true to override."
                )
            voices.append(Voice(name=prefix + audio.stem, audio_path=audio, ref_text=ref_text))
    for name in as_list(cfg.get("voice_names") or []):
        voices.append(Voice(name=str(name)))
    if not voices:
        raise ValueError("No voices: set voices_dir (name.wav + name.txt pairs) and/or voice_names")
    return voices


###############################################################################
# Text chunking
###############################################################################


def server_split(text: str, granularity: str = "sentence") -> List[str]:
    """Replicates the WS handler split so we can predict how a chunk will be cut server-side."""
    boundaries = SERVER_CLAUSE_BOUNDARIES if granularity == "clause" else SERVER_SENTENCE_BOUNDARIES
    pieces: List[str] = []
    start = 0
    for i, ch in enumerate(text):
        if ch in boundaries:
            seg = text[start:i + 1].strip()
            if seg:
                pieces.append(seg)
            start = i + 1
    tail = text[start:].strip()
    if tail:
        pieces.append(tail)
    return pieces


class Chunker:
    """Sentence segmentation + merging of short sentences, i.e. what the prod client sends to TTS."""

    def __init__(self, cfg: Optional[Dict[str, Any]]) -> None:
        cfg = cfg or {}
        self.cfg = cfg
        self.segmenter_name = str(cfg.get("segmenter", "rusenttokenize"))
        self.min_chars = int(cfg.get("min_chars", 0))
        self.max_chars = int(cfg.get("max_chars", 0))  # 0 = no limit when merging
        self.merge_short_tail = bool(cfg.get("merge_short_tail", True))
        self._split = self._make_splitter(self.segmenter_name)

    @staticmethod
    def _make_splitter(name: str) -> Callable[[str], List[str]]:
        if name == "rusenttokenize":
            try:
                from rusenttokenize import ru_sent_tokenize
            except ImportError as exc:
                raise SystemExit("segmenter=rusenttokenize needs: pip install rusenttokenize") from exc
            return lambda t: [s.strip() for s in ru_sent_tokenize(t) if s.strip()]
        if name == "razdel":
            try:
                from razdel import sentenize
            except ImportError as exc:
                raise SystemExit("segmenter=razdel needs: pip install razdel") from exc
            return lambda t: [s.text.strip() for s in sentenize(t) if s.text.strip()]
        if name == "regex":
            rx = re.compile(r"(?<=[.!?…])\s+")
            return lambda t: [s.strip() for s in rx.split(t) if s.strip()]
        if name == "none":
            return lambda t: [t.strip()] if t.strip() else []
        raise ValueError(f"Unknown segmenter: {name}")

    def sentences(self, text: str) -> List[str]:
        return self._split(" ".join(text.split()))

    def chunk(self, text: str) -> List[str]:
        sents = self.sentences(text)
        if not sents:
            return []
        if self.min_chars <= 0:
            return sents
        chunks: List[str] = []
        cur = ""
        for s in sents:
            candidate = f"{cur} {s}".strip()
            if cur and self.max_chars > 0 and len(candidate) > self.max_chars:
                chunks.append(cur)
                cur = s
            else:
                cur = candidate
            if len(cur) >= self.min_chars:
                chunks.append(cur)
                cur = ""
        if cur:
            if self.merge_short_tail and chunks and (self.max_chars <= 0 or len(chunks[-1]) + 1 + len(cur) <= self.max_chars):
                chunks[-1] = f"{chunks[-1]} {cur}"
            else:
                chunks.append(cur)
        return chunks

    def meta(self) -> Dict[str, Any]:
        return {
            "segmenter": self.segmenter_name,
            "min_chars": self.min_chars,
            "max_chars": self.max_chars,
            "merge_short_tail": self.merge_short_tail,
        }


TAG_RE = re.compile(r"\[[^\[\]]+\]")


class FrameCap:
    """Optional per-segment max_new_tokens from text length, as the drama1m generator does
    (common/lib/drama_gen.js capFrames): a runaway take (Drama 3 on Russian sometimes keeps talking or goes
    silent until the cap) then ends near the expected length instead of at the global max_new_tokens.

      seconds = chars_without_tags / chars_per_sec + sec_per_tag * tags + pad_sec
      cap     = min(payload max_new_tokens, ceil(seconds * frames_per_sec))"""

    def __init__(self, cfg: Optional[Dict[str, Any]]) -> None:
        cfg = cfg or {}
        self.enabled = bool(cfg) and bool(cfg.get("enabled", True))
        self.chars_per_sec = float(cfg.get("chars_per_sec", 6.0))
        self.sec_per_tag = float(cfg.get("sec_per_tag", 4.0))
        self.pad_sec = float(cfg.get("pad_sec", 3.0))
        self.frames_per_sec = float(cfg.get("frames_per_sec", 44100 / 2048))

    def frames(self, text: str) -> int:
        tags = len(TAG_RE.findall(text))
        chars = len(TAG_RE.sub("", text).strip())
        sec = chars / self.chars_per_sec + self.sec_per_tag * tags + self.pad_sec
        return int(math.ceil(sec * self.frames_per_sec))

    def apply(self, body: Dict[str, Any], texts: List[str]) -> None:
        if not self.enabled or not texts:
            return
        cap = max(self.frames(t) for t in texts)
        cur = body.get("max_new_tokens")
        body["max_new_tokens"] = min(int(cur), cap) if cur else cap

    def meta(self) -> Dict[str, Any]:
        if not self.enabled:
            return {"enabled": False}
        return {"enabled": True, "chars_per_sec": self.chars_per_sec, "sec_per_tag": self.sec_per_tag,
                "pad_sec": self.pad_sec, "frames_per_sec": round(self.frames_per_sec, 4)}


###############################################################################
# Turn specs
###############################################################################


@dataclass
class TurnSpec:
    """One unit of work: a piece of text spoken by one voice, sent as one or more segments."""

    index: int
    mode: str
    voice: str
    segments: List[str]
    source: str
    component: Optional[str] = None
    target_chars: Optional[int] = None
    payload: Dict[str, Any] = field(default_factory=dict)


def expand_runs(runs: List[Dict[str, Any]], defaults: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Cartesian product of list-valued axes: concurrency x target_chars x transport x pipeline_depth."""
    expanded: List[Dict[str, Any]] = []
    for raw in runs:
        base_name = str(raw.get("name", raw.get("mode", "run")))
        transports = as_list(raw.get("transport", defaults.get("transport", "http")))
        concs = as_list(raw.get("concurrency", 1))
        targets = as_list(raw.get("target_chars", None))
        depths = as_list(raw.get("pipeline_depth", defaults.get("pipeline_depth", 1)))
        for transport, c, t in itertools.product(transports, concs, targets):
            if transport not in {"http", "ws"}:
                raise ValueError(f"{base_name}: transport must be http or ws, got {transport!r}")
            for d in (depths if transport == "http" else [1]):
                run = copy.deepcopy(raw)
                run["transport"] = transport
                run["concurrency"] = int(c)
                run["pipeline_depth"] = int(d)
                parts = [base_name, transport + (f"_d{int(d)}" if transport == "http" else "")]
                if t is None:
                    run.pop("target_chars", None)
                else:
                    run["target_chars"] = int(t)
                    parts.append(f"ch{int(t)}")
                parts.append(f"c{int(c)}")
                run["_base_name"] = base_name
                run["name"] = "_".join(parts)
                run["_profile_key"] = {
                    "base_name": base_name,
                    "mode": run.get("mode", "dialog_replay"),
                    "transport": transport,
                    "pipeline_depth": int(d) if transport == "http" else None,
                    "target_chars": run.get("target_chars"),
                    "concurrency": int(c),
                    "total_requests": int(run.get("total_requests", 1)),
                }
                expanded.append(run)
    return expanded


class SpecBuilder:
    def __init__(self, dialogues: List[Dialogue], voices: List[Voice], speak_roles: List[str],
                 dialog_max_chars: int = 0) -> None:
        self.dialogues = dialogues
        self.voices = voices
        self.speak_roles = set(speak_roles)
        self.dialog_max_chars = int(dialog_max_chars or 0)   # 0 = keep every turn
        self.pool_stats: Dict[str, Any] = {}

    def _voice(self, i: int) -> str:
        return self.voices[i % len(self.voices)].name

    def _corpus(self, chunker: Chunker) -> List[str]:
        sents: List[str] = []
        for d in self.dialogues:
            for m in d.messages:
                if m["role"] in self.speak_roles:
                    sents.extend(chunker.sentences(m["content"]))
        if not sents:
            raise ValueError(f"No sentences with roles {sorted(self.speak_roles)} in dialogues")
        return sents

    def fixed_text(self, n: int, target_chars: int, chunker: Chunker, offset: int = 0) -> List[TurnSpec]:
        """Texts of >= target_chars built from whole corpus sentences, sent as ONE segment.

        Measures a single generation of a given length. Note: over ws the server still re-splits on
        .!? so use http for a clean single-generation number."""
        corpus = self._corpus(chunker)
        specs = []
        stride = max(1, len(corpus) // max(1, n))
        for i in range(n):
            pos = (offset + i) * stride
            parts: List[str] = []
            while len(" ".join(parts)) < target_chars:
                parts.append(corpus[pos % len(corpus)])
                pos += 1
                if len(parts) > len(corpus) * 2:
                    break
            specs.append(TurnSpec(
                index=i, mode="fixed_text", voice=self._voice(offset + i),
                segments=[" ".join(parts)], source=f"corpus@{(offset + i) * stride}", target_chars=target_chars,
            ))
        return specs

    def dialog_pool(self, chunker: Chunker) -> List[TurnSpec]:
        """Each spoken turn of each dialogue; the voice is fixed per dialogue. Turns longer than
        dialog_max_chars (all segments together) are dropped whole, never cut."""
        pool: List[TurnSpec] = []
        dropped = 0
        for d_idx, d in enumerate(self.dialogues):
            voice = self._voice(d_idx)
            for m_idx, m in enumerate(d.messages):
                if m["role"] not in self.speak_roles:
                    continue
                segs = chunker.chunk(m["content"])
                if not segs:
                    continue
                if self.dialog_max_chars and sum(len(x) for x in segs) > self.dialog_max_chars:
                    dropped += 1
                    continue
                pool.append(TurnSpec(index=0, mode="dialog_replay", voice=voice, segments=segs,
                                     source=f"{d.path.name}#{m_idx}"))
        if not pool:
            raise ValueError("dialog_replay: no spoken turns found")
        self.pool_stats = {"turns": len(pool), "dropped_over_max_chars": dropped,
                           "dialog_max_chars": self.dialog_max_chars or None}
        return pool

    def dialog_replay(self, n: int, chunker: Chunker, shuffle: bool, rng: random.Random) -> List[TurnSpec]:
        pool = self.dialog_pool(chunker)
        if shuffle:
            rng.shuffle(pool)
        return [copy.deepcopy(pool[i % len(pool)]) for i in range(n)]


def allocate_weighted_counts(total: int, weights: List[float]) -> List[int]:
    if total <= 0:
        return [0] * len(weights)
    if any(w < 0 for w in weights) or sum(weights) <= 0:
        raise ValueError("mix weights must be non-negative with a positive sum")
    raw = [total * w / sum(weights) for w in weights]
    counts = [int(math.floor(x)) for x in raw]
    remainder = total - sum(counts)
    for _, idx in sorted(((raw[i] - counts[i], i) for i in range(len(weights))), reverse=True)[:remainder]:
        counts[idx] += 1
    return counts


def build_specs(run: Dict[str, Any], builder: SpecBuilder, base_chunking: Dict[str, Any],
                base_payload: Dict[str, Any], rng: random.Random) -> List[TurnSpec]:
    mode = run.get("mode", "dialog_replay")
    total = int(run.get("total_requests", 1))
    run_payload = deep_merge(base_payload, run.get("payload"))
    run_chunking = deep_merge(base_chunking, run.get("chunking"))

    def make(component: Dict[str, Any], n: int, offset: int) -> List[TurnSpec]:
        cmode = component.get("mode", "dialog_replay")
        chunker = Chunker(deep_merge(run_chunking, component.get("chunking")))
        if cmode == "fixed_text":
            if component.get("target_chars") is None:
                raise ValueError(f"{run['name']}: fixed_text needs target_chars")
            specs = builder.fixed_text(n, int(component["target_chars"]), chunker, offset=offset)
        elif cmode == "dialog_replay":
            specs = builder.dialog_replay(n, chunker, bool(component.get("shuffle", run.get("shuffle", False))), rng)
        else:
            raise ValueError(f"Unknown mode: {cmode}")
        payload = deep_merge(run_payload, component.get("payload"))
        for s in specs:
            s.payload = payload
            s.component = component.get("name")
        return specs

    if mode == "mix":
        components = run.get("components") or run.get("mix") or []
        if not components:
            raise ValueError(f"{run['name']}: mix needs components")
        counts = allocate_weighted_counts(total, [float(c.get("weight", 1.0)) for c in components])
        specs: List[TurnSpec] = []
        offset = 0
        for comp, n in zip(components, counts):
            specs.extend(make(comp, n, offset))
            offset += n
        if run.get("shuffle", True):
            rng.shuffle(specs)
    else:
        specs = make(run, total, 0)
        if run.get("shuffle", False) and mode != "dialog_replay":
            rng.shuffle(specs)
    for i, s in enumerate(specs):
        s.index = i
    return specs


###############################################################################
# Results
###############################################################################


@dataclass
class SegmentResult:
    index: int
    client_segment: int
    text: str
    send_t: float                       # when the client sent / requested it
    start_t: float                      # when the server could start it (ws: after previous finished)
    first_byte_t: Optional[float] = None
    last_byte_t: Optional[float] = None
    chunks: List[Tuple[float, int]] = field(default_factory=list)
    nbytes: int = 0
    sample_rate: Optional[int] = None
    ok: bool = True
    error: Optional[str] = None
    request_id: Optional[str] = None
    finish_reason: Optional[str] = None
    usage: Optional[Dict[str, Any]] = None


@dataclass
class TurnResult:
    spec: TurnSpec
    transport: str
    ok: bool = True
    error: Optional[str] = None
    t0: float = 0.0
    connect_sec: Optional[float] = None
    end_t: Optional[float] = None
    segments: List[SegmentResult] = field(default_factory=list)
    metrics: Dict[str, Any] = field(default_factory=dict)


def audio_sec(nbytes: int, sample_rate: int) -> float:
    return nbytes / PCM_BYTES_PER_SAMPLE / sample_rate


def analyze_turn(tr: TurnResult, play: Dict[str, Any], default_sr: int) -> Dict[str, Any]:
    """Per-turn metrics including a playback simulation.

    Playback: audio is played in segment order. It starts once jitter_buffer_ms of contiguous audio
    has arrived (or the whole turn, if shorter). A stall happens when the next piece of audio is due
    but has not arrived yet; playback resumes as soon as it arrives (no re-buffering)."""
    jitter = float(play.get("jitter_buffer_ms", 200)) / 1000.0
    min_stall = float(play.get("min_stall_ms", 10)) / 1000.0
    segs = [s for s in tr.segments if s.chunks]
    out: Dict[str, Any] = {}
    if not segs:
        return out

    stream: List[Tuple[float, float]] = []  # (arrival, audio seconds) in playback order
    seg_rows = []
    for s in segs:
        sr = s.sample_rate or default_sr
        for t, n in s.chunks:
            stream.append((t, audio_sec(n, sr)))
        a = audio_sec(s.nbytes, sr)
        gen = (s.last_byte_t - s.start_t) if s.last_byte_t is not None else None
        seg_rows.append({
            "ttfa": (s.first_byte_t - s.start_t) if s.first_byte_t is not None else None,
            "e2e": gen,
            "audio": a,
            "rtf": (gen / a) if gen is not None and a > 0 else None,
            "chars": len(s.text),
            "intervals": [b[0] - a_[0] for a_, b in zip(s.chunks, s.chunks[1:])],
        })

    # Contiguous availability: a chunk is playable only when all chunks before it have arrived.
    avail = []
    m = -math.inf
    for t, _ in stream:
        m = max(m, t)
        avail.append(m)
    total_audio = sum(a for _, a in stream)

    cum = 0.0
    play_start = avail[-1]
    for (t, a), av in zip(stream, avail):
        cum += a
        if cum >= jitter:
            play_start = av
            break

    stall_total = 0.0
    stall_count = 0
    played = 0.0
    for (t, a), av in zip(stream, avail):
        due = play_start + played + stall_total
        if av > due:
            gap = av - due
            stall_total += gap
            if gap >= min_stall:
                stall_count += 1
        played += a

    gaps = []
    for prev, nxt in zip(segs, segs[1:]):
        if prev.last_byte_t is not None and nxt.first_byte_t is not None:
            gaps.append(nxt.first_byte_t - prev.last_byte_t)

    last = max(s.last_byte_t for s in segs if s.last_byte_t is not None)
    e2e = last - tr.t0
    out.update({
        "ttfa": segs[0].first_byte_t - tr.t0,
        "playback_start": play_start - tr.t0,
        "e2e": e2e,
        "audio_sec": total_audio,
        "rtf": e2e / total_audio if total_audio > 0 else None,
        "stall_count": stall_count,
        "stall_sec": stall_total,
        "chars": sum(len(s.text) for s in segs),
        "segments": seg_rows,
        "inter_segment_gaps": gaps,
        "client_segments": len(tr.spec.segments),
        "server_segments": len(tr.segments),
    })
    return out


###############################################################################
# Transports
###############################################################################


async def sleep_until(t: float) -> None:
    delay = t - time.perf_counter()
    if delay > 0:
        await asyncio.sleep(delay)


class HttpTransport:
    def __init__(self, client: httpx.AsyncClient, base_url: str, model: str, headers: Dict[str, str],
                 default_sr: int, fetch_outcome: bool, frame_cap: FrameCap) -> None:
        self.client = client
        self.url = f"{base_url}/v1/audio/speech"
        self.outcome_url = f"{base_url}/v1/audio/speech/" + "{rid}"
        self.model = model
        self.headers = headers
        self.default_sr = default_sr
        self.fetch_outcome = fetch_outcome
        self.frame_cap = frame_cap
        self.outcome_tasks: List[asyncio.Task] = []

    async def _segment(self, spec: TurnSpec, k: int, text: str) -> SegmentResult:
        body = deep_merge(spec.payload, {
            "model": self.model, "voice": spec.voice, "input": text,
            "stream": True, "response_format": "pcm",
        })
        self.frame_cap.apply(body, [text])
        now = time.perf_counter()
        seg = SegmentResult(index=k, client_segment=k, text=text, send_t=now, start_t=now)
        try:
            async with self.client.stream("POST", self.url, json=body, headers=self.headers) as resp:
                if resp.status_code != 200:
                    raw = await resp.aread()
                    seg.ok = False
                    seg.error = f"HTTP {resp.status_code}: {raw[:240].decode('utf-8', 'replace')}"
                    return seg
                sr = resp.headers.get("x-sample-rate")
                seg.sample_rate = int(sr) if sr and sr.isdigit() and int(sr) > 0 else None
                seg.request_id = resp.headers.get("x-sglang-omni-speech-id")
                async for chunk in resp.aiter_raw():
                    if not chunk:
                        continue
                    t = time.perf_counter()
                    if seg.first_byte_t is None:
                        seg.first_byte_t = t
                    seg.last_byte_t = t
                    seg.chunks.append((t, len(chunk)))
                    seg.nbytes += len(chunk)
            if seg.nbytes == 0:
                seg.ok = False
                seg.error = "empty audio stream"
        except Exception as exc:
            seg.ok = False
            seg.error = f"{type(exc).__name__}: {exc}"
        if self.fetch_outcome and seg.request_id:
            self.outcome_tasks.append(asyncio.create_task(self._outcome(seg)))
        return seg

    async def _outcome(self, seg: SegmentResult) -> None:
        try:
            r = await self.client.get(self.outcome_url.format(rid=seg.request_id), headers=self.headers)
            if r.status_code == 200:
                data = r.json()
                seg.finish_reason = data.get("finish_reason")
                seg.usage = data.get("usage")
        except Exception:
            pass

    async def run_turn(self, spec: TurnSpec, depth: int, interval: float) -> TurnResult:
        tr = TurnResult(spec=spec, transport="http")
        tr.t0 = time.perf_counter()
        sem = asyncio.Semaphore(max(1, depth))
        tasks: List[asyncio.Task] = []

        async def guarded(k: int, text: str) -> SegmentResult:
            try:
                return await self._segment(spec, k, text)
            finally:
                sem.release()

        for k, text in enumerate(spec.segments):
            await sleep_until(tr.t0 + k * interval)
            await sem.acquire()
            tasks.append(asyncio.create_task(guarded(k, text)))
        tr.segments = list(await asyncio.gather(*tasks))
        tr.end_t = time.perf_counter()
        bad = [s for s in tr.segments if not s.ok]
        if bad:
            tr.ok = False
            tr.error = bad[0].error
        return tr


def ws_connect(url: str, headers: Dict[str, str], open_timeout: float):
    kwargs: Dict[str, Any] = {"max_size": None, "ping_interval": None, "open_timeout": open_timeout}
    if headers:
        try:
            return websockets.connect(url, additional_headers=headers, **kwargs)
        except TypeError:  # websockets < 14
            return websockets.connect(url, extra_headers=headers, **kwargs)
    return websockets.connect(url, **kwargs)


class WsTransport:
    def __init__(self, base_url: str, model: str, headers: Dict[str, str], default_sr: int,
                 split_granularity: str, connect_timeout: float, frame_cap: FrameCap) -> None:
        self.url = f"{http_to_ws(base_url)}/v1/audio/speech/stream"
        self.model = model
        self.headers = headers
        self.default_sr = default_sr
        self.split_granularity = split_granularity
        self.connect_timeout = connect_timeout
        self.frame_cap = frame_cap

    async def run_turn(self, spec: TurnSpec, send_ahead: int, interval: float) -> TurnResult:
        tr = TurnResult(spec=spec, transport="ws")
        n = len(spec.segments)
        c0 = time.perf_counter()
        try:
            async with ws_connect(self.url, self.headers, self.connect_timeout) as ws:
                session = deep_merge(spec.payload, {
                    "model": self.model, "voice": spec.voice, "response_format": "pcm",
                    "stream_audio": True, "split_granularity": self.split_granularity,
                })
                # One session config for the whole turn: cap by its longest segment.
                self.frame_cap.apply(session, spec.segments)
                await ws.send(json.dumps({"type": "session.config", "session": session}))
                first = json.loads(await ws.recv())
                if first.get("type") != "session.configured":
                    raise RuntimeError(f"session.config rejected: {json.dumps(first, ensure_ascii=False)[:240]}")
                tr.t0 = time.perf_counter()
                tr.connect_sec = tr.t0 - c0

                send_lock = asyncio.Lock()
                permits = asyncio.Semaphore(1 + max(0, send_ahead))
                send_times: List[float] = [math.nan] * n
                committed = 0
                all_committed = asyncio.Event()

                async def sender() -> None:
                    for k, text in enumerate(spec.segments):
                        await sleep_until(tr.t0 + k * interval)
                        await permits.acquire()
                        async with send_lock:
                            send_times[k] = time.perf_counter()
                            await ws.send(json.dumps({"type": "input.text", "text": text}))
                            await ws.send(json.dumps({"type": "input.commit"}))
                    await all_committed.wait()
                    async with send_lock:
                        await ws.send(json.dumps({"type": "input.done"}))

                sender_task = asyncio.create_task(sender())
                cur: Optional[SegmentResult] = None
                prev_done_t: Optional[float] = None
                errors: List[str] = []
                try:
                    async for msg in ws:
                        t = time.perf_counter()
                        if isinstance(msg, (bytes, bytearray)):
                            if cur is None:
                                continue
                            if cur.first_byte_t is None:
                                cur.first_byte_t = t
                            cur.last_byte_t = t
                            cur.chunks.append((t, len(msg)))
                            cur.nbytes += len(msg)
                            continue
                        ev = json.loads(msg)
                        et = ev.get("type")
                        if et == "audio.start":
                            send_t = send_times[committed] if committed < n else t
                            start_t = max(send_t, prev_done_t) if prev_done_t is not None else send_t
                            cur = SegmentResult(
                                index=len(tr.segments), client_segment=committed,
                                text=str(ev.get("sentence_text", "")), send_t=send_t, start_t=start_t,
                                sample_rate=int(ev["sample_rate"]) if ev.get("sample_rate") else None,
                                request_id=ev.get("id"),
                            )
                            tr.segments.append(cur)
                        elif et == "audio.done":
                            prev_done_t = t
                            if cur is not None:
                                if ev.get("error"):
                                    cur.ok = False
                                    cur.error = cur.error or "audio.done error=true"
                                elif cur.nbytes == 0:
                                    cur.ok = False
                                    cur.error = "empty audio"
                            cur = None
                        elif et == "input.committed":
                            prev_done_t = t
                            committed += 1
                            permits.release()
                            if committed >= n:
                                all_committed.set()
                        elif et == "error":
                            err = ev.get("error") or ev
                            errors.append(json.dumps(err, ensure_ascii=False)[:240])
                            if cur is not None:
                                cur.ok = False
                                cur.error = errors[-1]
                        elif et == "session.done":
                            break
                finally:
                    sender_task.cancel()
                    await asyncio.gather(sender_task, return_exceptions=True)
                if committed < n:
                    raise RuntimeError(f"session ended after {committed}/{n} commits; errors={errors[:2]}")
                if errors:
                    tr.ok = False
                    tr.error = errors[0]
        except Exception as exc:
            tr.ok = False
            tr.error = f"{type(exc).__name__}: {exc}"
        if tr.t0 == 0.0:
            tr.t0 = c0
        tr.end_t = time.perf_counter()
        bad = [s for s in tr.segments if not s.ok]
        if bad and tr.ok:
            tr.ok = False
            tr.error = bad[0].error
        return tr


###############################################################################
# GPU monitor
###############################################################################


class GpuMonitor:
    """Samples NVML in a thread. Only meaningful when the bench runs on the server host.

    device_index: an index, a list of indices (e.g. engine and vocoder on different cards) or "all".
    NVML numbers cards physically, regardless of CUDA_VISIBLE_DEVICES of the server."""

    def __init__(self, cfg: Dict[str, Any]) -> None:
        self.enabled = bool(cfg.get("enabled", True))
        self.interval = float(cfg.get("interval_ms", 200)) / 1000.0
        self.error: Optional[str] = None
        self._nvml = None
        self._devices: List[Dict[str, Any]] = []   # {index, handle, name, total_mb}
        self._samples: Dict[int, List[Tuple[float, float, float, Optional[float]]]] = {}
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        if not self.enabled:
            return
        try:
            import pynvml  # provided by nvidia-ml-py
            pynvml.nvmlInit()
            self._nvml = pynvml
            raw = cfg.get("device_index", 0)
            indices = list(range(pynvml.nvmlDeviceGetCount())) if raw == "all" else [int(i) for i in as_list(raw)]
            for i in indices:
                h = pynvml.nvmlDeviceGetHandleByIndex(i)
                name = pynvml.nvmlDeviceGetName(h)
                self._devices.append({
                    "index": i, "handle": h,
                    "name": name.decode() if isinstance(name, bytes) else str(name),
                    "total_mb": pynvml.nvmlDeviceGetMemoryInfo(h).total / 2**20,
                })
        except Exception as exc:
            self.enabled = False
            self.error = f"{type(exc).__name__}: {exc}"

    def describe(self) -> str:
        return ", ".join(f"{d['index']}: {d['name']}" for d in self._devices) if self.enabled else f"off ({self.error})"

    def _loop(self) -> None:
        nv = self._nvml
        while not self._stop.is_set():
            for d in self._devices:
                try:
                    util = nv.nvmlDeviceGetUtilizationRates(d["handle"])
                    mem = nv.nvmlDeviceGetMemoryInfo(d["handle"])
                    try:
                        power = nv.nvmlDeviceGetPowerUsage(d["handle"]) / 1000.0
                    except Exception:
                        power = None
                    self._samples[d["index"]].append((float(util.gpu), float(util.memory), mem.used / 2**20, power))
                except Exception as exc:
                    self.error = f"{type(exc).__name__}: {exc}"
            self._stop.wait(self.interval)

    def start(self) -> None:
        if not self.enabled:
            return
        self._samples = {d["index"]: [] for d in self._devices}
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self) -> Dict[str, Any]:
        if not self.enabled:
            return {"enabled": False, "devices": [], "error": self.error}
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=2)
        devices = []
        for d in self._devices:
            s = self._samples.get(d["index"], [])
            devices.append({
                "index": d["index"],
                "name": d["name"],
                "total_mem_mb": round(d["total_mb"], 1),
                "samples": len(s),
                "util_pct": stat_block(x[0] for x in s),
                "mem_bw_util_pct": stat_block(x[1] for x in s),
                "mem_used_mb": stat_block(x[2] for x in s),
                "power_w": stat_block(x[3] for x in s),
            })
        return {"enabled": True, "interval_ms": round(self.interval * 1000), "devices": devices, "error": self.error}


###############################################################################
# Runner
###############################################################################


async def register_voices(client: httpx.AsyncClient, base_url: str, voices: List[Voice], consent: str,
                          headers: Dict[str, str]) -> None:
    for v in voices:
        if v.audio_path is None:
            continue
        data = {"name": v.name, "consent": consent}
        if v.ref_text:
            data["ref_text"] = v.ref_text
        files = {"audio_sample": (v.audio_path.name, v.audio_path.read_bytes(), AUDIO_SUFFIXES[v.audio_path.suffix.lower()])}
        r = await client.post(f"{base_url}/v1/audio/voices", data=data, files=files, headers=headers)
        if r.status_code >= 300:
            raise RuntimeError(f"voice upload {v.name} failed: HTTP {r.status_code} {r.text[:300]}")
        print(f"  registered voice {v.name} ({v.audio_path.name}, ref_text={'yes' if v.ref_text else 'no'})")
    r = await client.get(f"{base_url}/v1/audio/voices", headers=headers)
    if r.status_code == 200:
        listed = set(r.json().get("voices", [])) | {u.get("name") for u in r.json().get("uploaded_voices", [])}
        missing = [v.name for v in voices if v.name not in listed]
        if missing:
            raise RuntimeError(f"voices not known to server: {missing}")


async def run_turns(specs: List[TurnSpec], concurrency: int, do_turn, transport: str, timeout: float,
                    desc: str, mininterval: float) -> List[TurnResult]:
    """Closed loop: `concurrency` workers take turns from one queue. One shared progress bar."""
    queue: asyncio.Queue = asyncio.Queue()
    for s in specs:
        queue.put_nowait(s)
    results: List[TurnResult] = []
    errors = 0
    bar = tqdm(total=len(specs), desc=desc, unit="turn", file=sys.stdout, dynamic_ncols=True,
               mininterval=mininterval, smoothing=0.1)

    async def worker() -> None:
        nonlocal errors
        while True:
            try:
                spec = queue.get_nowait()
            except asyncio.QueueEmpty:
                return
            try:
                tr = await asyncio.wait_for(do_turn(spec), timeout=timeout)
            except asyncio.TimeoutError:
                tr = TurnResult(spec=spec, transport=transport, ok=False, error=f"turn timeout {timeout:g}s")
            results.append(tr)
            errors += 0 if tr.ok else 1
            bar.set_postfix_str(f"ok={len(results) - errors} err={errors}", refresh=False)
            bar.update(1)

    try:
        await asyncio.gather(*(worker() for _ in range(max(1, concurrency))))
    finally:
        bar.close()
    return results


def summarize(results: List[TurnResult], duration: float, play: Dict[str, Any], default_sr: int,
              max_interval_samples: int) -> Dict[str, Any]:
    for r in results:
        r.metrics = analyze_turn(r, play, default_sr) if r.ok else {}
    ok = [r for r in results if r.ok and r.metrics]
    segs = [row for r in ok for row in r.metrics["segments"]]
    intervals: List[float] = []
    for row in segs:
        if len(intervals) >= max_interval_samples:
            break
        intervals.extend(row["intervals"][: max_interval_samples - len(intervals)])
    all_segs = [s for r in results for s in r.segments]
    audio_total = sum(r.metrics["audio_sec"] for r in ok)
    stalled = sum(1 for r in ok if r.metrics["stall_count"] > 0)
    err_counter = Counter((r.error or "")[:240] for r in results if not r.ok)
    finish = Counter(s.finish_reason for s in all_segs if s.finish_reason)
    client_segs = sum(r.metrics["client_segments"] for r in ok)
    server_segs = sum(r.metrics["server_segments"] for r in ok)
    srs = Counter(s.sample_rate for s in all_segs if s.sample_rate)

    return {
        "turns": {
            "total": len(results), "success": len(ok), "error": len(results) - len(ok),
            "success_rate": round(len(ok) / len(results), 6) if results else None,
        },
        "segments": {
            "total": len(all_segs), "error": sum(1 for s in all_segs if not s.ok),
            "client_total": client_segs, "server_total": server_segs,
            "server_extra_splits": server_segs - client_segs,
        },
        "throughput": {
            "duration_sec": round(duration, 6),
            "turns_per_sec": round(len(ok) / duration, 6) if duration > 0 else None,
            "segments_per_sec": round(len(segs) / duration, 6) if duration > 0 else None,
            "audio_sec_per_sec": round(audio_total / duration, 6) if duration > 0 else None,
            "chars_per_sec": round(sum(r.metrics["chars"] for r in ok) / duration, 6) if duration > 0 else None,
            "audio_total_sec": round(audio_total, 3),
            "note": "audio_sec_per_sec = seconds of speech produced per wall-clock second, i.e. how many "
                    "real-time streams the server sustained; successful turns only",
        },
        "playback": {
            "jitter_buffer_ms": float(play.get("jitter_buffer_ms", 200)),
            "min_stall_ms": float(play.get("min_stall_ms", 10)),
            "turns_with_stall": stalled,
            "turns_with_stall_rate": round(stalled / len(ok), 6) if ok else None,
            "stall_count": stat_block(r.metrics["stall_count"] for r in ok),
            "stall_sec": stat_block(r.metrics["stall_sec"] for r in ok),
        },
        "ttfa_sec": stat_block(r.metrics["ttfa"] for r in ok),
        "playback_start_sec": stat_block(r.metrics["playback_start"] for r in ok),
        "e2e_sec": stat_block(r.metrics["e2e"] for r in ok),
        "audio_sec": stat_block(r.metrics["audio_sec"] for r in ok),
        "rtf": stat_block(r.metrics["rtf"] for r in ok),
        "connect_sec": stat_block(r.connect_sec for r in results if r.connect_sec is not None),
        "segment_ttfa_sec": stat_block(row["ttfa"] for row in segs),
        "segment_e2e_sec": stat_block(row["e2e"] for row in segs),
        "segment_audio_sec": stat_block(row["audio"] for row in segs),
        "segment_rtf": stat_block(row["rtf"] for row in segs),
        "segment_chars": stat_block(row["chars"] for row in segs),
        "segments_per_turn": stat_block(r.metrics["server_segments"] for r in ok),
        "chunk_interval_sec": stat_block(intervals),
        "inter_segment_gap_sec": stat_block(g for r in ok for g in r.metrics["inter_segment_gaps"]),
        "finish_reasons": dict(finish),
        "sample_rates": {str(k): v for k, v in srs.items()},
        "components": dict(Counter(r.spec.component for r in results if r.spec.component)),
        "voices": dict(Counter(r.spec.voice for r in results)),
        "errors": {"top": [{"error": e, "count": c} for e, c in err_counter.most_common(10)]},
    }


def plan_meta(specs: List[TurnSpec], granularity: str) -> Dict[str, Any]:
    seg_lens = [len(s) for sp in specs for s in sp.segments]
    extra = sum(len(server_split(s, granularity)) - 1 for sp in specs for s in sp.segments)
    return {
        "turns": len(specs),
        "segments": len(seg_lens),
        "segments_per_turn": stat_block(len(sp.segments) for sp in specs),
        "segment_chars": stat_block(seg_lens),
        "predicted_ws_extra_splits": extra,
        "note": "predicted_ws_extra_splits: how many additional pieces the WS handler would cut "
                "(it splits on every .!? including abbreviations and decimals)",
    }


def make_turn_fn(run: Dict[str, Any], cfg: Dict[str, Any], http_t: "HttpTransport", ws_t: "WsTransport"):
    interval = float(run.get("segment_interval_ms", cfg.get("segment_interval_ms", 0))) / 1000.0
    if run["transport"] == "http":
        depth = int(run.get("pipeline_depth", 1))
        return lambda spec: http_t.run_turn(spec, depth, interval)
    ahead = int(run.get("ws_send_ahead", cfg.get("ws_send_ahead", 0)))
    if 2 * (ahead + 1) > SERVER_MAX_BUFFERED_MESSAGES:
        raise ValueError(f"ws_send_ahead={ahead} would overflow the server WS buffer ({SERVER_MAX_BUFFERED_MESSAGES} msgs)")
    return lambda spec: ws_t.run_turn(spec, ahead, interval)


def default_levels(max_conc: int) -> List[int]:
    levels = [1]
    while levels[-1] * 4 < max_conc:
        levels.append(levels[-1] * 4)
    if max_conc > levels[-1]:
        levels.append(max_conc)
    return levels


async def run_warmup(cfg: Dict[str, Any], builder: "SpecBuilder", runs: List[Dict[str, Any]],
                     http_t: "HttpTransport", ws_t: "WsTransport", voices: List["Voice"],
                     base_chunking: Dict[str, Any], base_payload: Dict[str, Any],
                     timeout: float, seed: int, mininterval: float) -> bool:
    """Not recorded. Three phases:
      1. voice priming: one turn per voice, sequentially (puts every reference prefix into the radix cache);
      2. ramp: every transport used in the runs at growing concurrency, mixing dialog turns with the
         fixed_text lengths from the runs, so prefill/decode/vocoder see the shapes and batch sizes of the bench;
      3. stabilization: rounds at the top level until p50 segment TTFA stops moving.
    Returns True if anything ran."""
    warm = cfg.get("warmup")
    if warm is None or warm is False or (isinstance(warm, dict) and not warm.get("enabled", True)):
        print("[warmup] disabled")
        return False
    warm = warm if isinstance(warm, dict) else {}
    transports = as_list(warm.get("transports") or sorted({r["transport"] for r in runs}))
    max_conc = max(int(r["concurrency"]) for r in runs)
    levels = sorted({int(x) for x in as_list(warm.get("concurrency_levels") or default_levels(max_conc))})
    per_worker = int(warm.get("turns_per_worker", 2))
    min_turns = int(warm.get("min_turns_per_level", 8))
    depth = max([int(r.get("pipeline_depth", 1)) for r in runs if r["transport"] == "http"] or [1])
    lengths = sorted({int(r["target_chars"]) for r in runs if r.get("target_chars") is not None})
    for r in runs:
        for comp in r.get("components") or []:
            if comp.get("target_chars") is not None:
                lengths = sorted(set(lengths) | {int(comp["target_chars"])})
    until_stable = bool(warm.get("until_stable", True))
    tol = float(warm.get("stable_tolerance", 0.15))
    max_rounds = int(warm.get("max_stable_rounds", 5))
    play = cfg.get("playback") or {}
    default_sr = int(cfg.get("default_sample_rate", 44100))
    rng = random.Random(seed - 1)

    def wrun(transport: str, n: int) -> Dict[str, Any]:
        comps = [{"name": "dialog", "mode": "dialog_replay", "weight": 3, "shuffle": True}]
        comps += [{"name": f"fixed{L}", "mode": "fixed_text", "target_chars": L, "weight": 1} for L in lengths]
        return {"name": f"warmup_{transport}", "mode": "mix", "components": comps, "total_requests": n,
                "transport": transport, "pipeline_depth": depth if transport == "http" else 1, "shuffle": True}

    async def stage(label: str, run: Dict[str, Any], conc: int) -> Dict[str, Any]:
        specs = build_specs(run, builder, base_chunking, base_payload, rng)
        t = time.perf_counter()
        res = await run_turns(specs, conc, make_turn_fn(run, cfg, http_t, ws_t), run["transport"], timeout,
                              f"warmup {label}", mininterval)
        took = time.perf_counter() - t
        rec = summarize(res, took, play, default_sr, 10000)
        bad = [r for r in res if not r.ok]
        print(f"[warmup] {label:<22} ok={rec['turns']['success']}/{len(res)} "
              f"seg_ttfa p50={rec['segment_ttfa_sec']['p50']} p95={rec['segment_ttfa_sec']['p95']} "
              f"seg_rtf p50={rec['segment_rtf']['p50']} ({took:.1f}s)", flush=True)
        if bad:
            print(f"[warn] warmup errors: {len(bad)}; first: {bad[0].error}", file=sys.stderr)
        return rec

    print(f"[warmup] transports={transports} levels={levels} http_depth={depth} fixed_lengths={lengths} (not recorded)")

    # 1. voice priming
    prime_specs = []
    for i, v in enumerate(voices):
        spec = builder.fixed_text(1, 80, Chunker({"segmenter": "regex"}), offset=i)[0]
        spec.voice = v.name
        spec.payload = deep_merge(base_payload, None)
        prime_specs.append(spec)
    prime_t = make_turn_fn({"transport": "http", "pipeline_depth": 1}, cfg, http_t, ws_t)
    prime = await run_turns(prime_specs, 1, prime_t, "http", timeout, "warmup voices", mininterval)
    ok = sum(1 for r in prime if r.ok)
    print(f"[warmup] voice priming          ok={ok}/{len(prime)}")
    if ok == 0:
        raise SystemExit(f"warmup: every priming request failed, server is not usable: {prime[0].error}")

    # 2. ramp
    for conc in levels:
        for tr in transports:
            n = max(min_turns, conc * per_worker)
            await stage(f"{tr} c={conc}", wrun(tr, n), conc)

    # 3. stabilization at the top level
    if until_stable:
        top = levels[-1]
        prev: Optional[float] = None
        for k in range(max_rounds):
            rec = await stage(f"stable#{k + 1} {transports[0]} c={top}", wrun(transports[0], max(min_turns, top * per_worker)), top)
            cur = rec["segment_ttfa_sec"]["p50"]
            if prev is not None and cur is not None and prev > 0 and abs(cur - prev) / prev <= tol:
                print(f"[warmup] stable: p50 seg_ttfa {prev:.3f} -> {cur:.3f} (tolerance {tol:.0%})")
                break
            prev = cur
        else:
            print(f"[warn] warmup: p50 seg_ttfa still moving after {max_rounds} rounds; first profiles may be noisy", file=sys.stderr)
    return True


async def run_benchmark(cfg: Dict[str, Any], config_path: Path, skip_warmup: bool = False,
                        warmup_only: bool = False) -> None:
    config_dir = config_path.parent
    base_url = normalize_base_url(str(cfg.get("base_url", "http://127.0.0.1:8000")))
    model = str(cfg.get("model", "fishaudio/s2-pro"))
    headers = {"Authorization": f"Bearer {cfg['api_key']}"} if cfg.get("api_key") else {}
    out_path = resolve_path(config_dir, cfg.get("output_jsonl", "./run.jsonl"))
    assert out_path is not None
    if out_path.exists() and not warmup_only:
        if not cfg.get("overwrite_output"):
            raise SystemExit(f"{out_path} already exists: pick another run folder or set overwrite_output: true")
        out_path.unlink()

    default_sr = int(cfg.get("default_sample_rate", 44100))
    timeout = float(cfg.get("request_timeout_sec", 300))
    connect_timeout = float(cfg.get("connect_timeout_sec", 30))
    mininterval = float(cfg.get("progress_interval_sec", 10))
    seed = int(cfg.get("seed", 12345))
    pause = float(cfg.get("pause_between_runs_sec", 2))
    play = cfg.get("playback") or {}
    granularity = str(cfg.get("ws_split_granularity", "sentence"))
    max_interval_samples = int(cfg.get("max_interval_samples", 200000))
    base_payload = cfg.get("payload") or {}
    base_chunking = cfg.get("chunking") or {}
    frame_cap = FrameCap(cfg.get("max_new_tokens_from_text"))
    defaults = {"transport": cfg.get("transport", "http"), "pipeline_depth": cfg.get("pipeline_depth", 1)}

    voices = load_voices(cfg, config_dir)
    messages_path = resolve_path(config_dir, cfg.get("messages_dir", "./messages"))
    assert messages_path is not None
    dialogues = load_dialogues(messages_path)
    builder = SpecBuilder(dialogues, voices, as_list(cfg.get("speak_roles", ["assistant"])),
                          int(cfg.get("dialog_max_chars") or 0))
    if builder.dialog_max_chars:
        builder.dialog_pool(Chunker(base_chunking))
        print(f"Dialog pool: {builder.pool_stats['turns']} turns, {builder.pool_stats['dropped_over_max_chars']} "
              f"dropped as longer than dialog_max_chars={builder.dialog_max_chars}")
    runs = expand_runs(cfg.get("runs") or [], defaults)
    if not runs:
        raise ValueError("config has no runs")
    total_turns = sum(int(r.get("total_requests", 1)) for r in runs)
    revision = bench_revision()

    print(f"Loaded dialogues: {len(dialogues)} from {messages_path}")
    print(f"Voices: {[v.name for v in voices]}")
    print(f"Runs expanded: {len(runs)} profiles, {total_turns} turns")
    print(f"max_new_tokens from text: {frame_cap.meta()}")
    if not warmup_only:
        print(f"Output: {out_path}")

    limits = httpx.Limits(max_connections=None, max_keepalive_connections=None)
    tmo = httpx.Timeout(timeout, connect=connect_timeout)
    async with httpx.AsyncClient(timeout=tmo, limits=limits) as client:
        r = await client.get(f"{base_url}/health", headers=headers)
        if r.status_code != 200:
            raise SystemExit(f"{base_url}/health -> HTTP {r.status_code}")
        server_models: Optional[List[str]] = None
        try:
            r = await client.get(f"{base_url}/v1/models", headers=headers)
            server_models = [m.get("id") for m in r.json().get("data", [])] if r.status_code == 200 else None
        except Exception:
            pass
        print(f"Server models: {server_models}")
        if server_models and model not in server_models:
            print(f"[warn] model {model!r} is not in /v1/models {server_models}; requests may be rejected", file=sys.stderr)
        if cfg.get("register_voices", True):
            await register_voices(client, base_url, voices, str(cfg.get("voice_consent", "bench")), headers)

        http_t = HttpTransport(client, base_url, model, headers, default_sr,
                               bool(cfg.get("fetch_stream_outcome", True)), frame_cap)
        ws_t = WsTransport(base_url, model, headers, default_sr, granularity, connect_timeout, frame_cap)
        gpu = GpuMonitor(cfg.get("gpu_monitor") or {})
        print(f"GPU monitor: {gpu.describe()}")
        if not gpu.enabled:
            print(f"[warn] GPU monitor disabled: {gpu.error}", file=sys.stderr)

        if skip_warmup:
            print("[warmup] skipped (--skip-warmup)")
        elif await run_warmup(cfg, builder, runs, http_t, ws_t, voices, base_chunking, base_payload, timeout, seed,
                              mininterval):
            if warmup_only:
                print("[warmup] done")
                return
            await asyncio.sleep(pause)
        if warmup_only:
            return

        bench_t0 = time.perf_counter()
        turns_done = 0
        for i, run in enumerate(runs):
            # The sample depends on the series, concurrency and text length, not on transport / pipeline depth:
            # ws, http d1 and http d2 at one concurrency replay the same turns.
            sample_key = f"{run['_base_name']}|c{run['concurrency']}|ch{run.get('target_chars')}"
            sample_seed = seed + zlib.crc32(sample_key.encode())
            rng = random.Random(sample_seed)
            specs = build_specs(run, builder, base_chunking, base_payload, rng)
            conc = int(run["concurrency"])
            elapsed = time.perf_counter() - bench_t0
            rate = turns_done / elapsed if turns_done and elapsed > 0 else None
            eta = (total_turns - turns_done) / rate if rate else None
            print(f"\n[{i + 1}/{len(runs)}] {run['name']}: mode={run.get('mode', 'dialog_replay')} "
                  f"transport={run['transport']} concurrency={conc} turns={len(specs)} | "
                  f"overall {turns_done}/{total_turns} turns, {rate or 0:.2f} turn/s, "
                  f"elapsed {fmt_duration(elapsed)}, ETA {fmt_duration(eta)}", flush=True)
            do_turn = make_turn_fn(run, cfg, http_t, ws_t)
            http_t.outcome_tasks = []
            started = utc_now()
            gpu.start()
            t_start = time.perf_counter()
            results = await run_turns(specs, conc, do_turn, run["transport"], timeout, run["name"], mininterval)
            duration = time.perf_counter() - t_start
            gpu_summary = gpu.stop()
            turns_done += len(specs)
            if http_t.outcome_tasks:
                await asyncio.gather(*http_t.outcome_tasks, return_exceptions=True)
            recorder = summarize(results, duration, play, default_sr, max_interval_samples)

            row = {
                "meta": {
                    "run_id": str(uuid.uuid4()),
                    "run_name": run["name"],
                    "run_index": i,
                    "started_at": started,
                    "ended_at": utc_now(),
                    "duration_sec": round(duration, 6),
                    "profile": dict(run["_profile_key"], components=run.get("components")),
                    "mode": run.get("mode", "dialog_replay"),
                    "transport": run["transport"],
                    "pipeline_depth": run["pipeline_depth"] if run["transport"] == "http" else None,
                    "ws_send_ahead": int(run.get("ws_send_ahead", cfg.get("ws_send_ahead", 0))) if run["transport"] == "ws" else None,
                    "ws_split_granularity": granularity if run["transport"] == "ws" else None,
                    "segment_interval_ms": float(run.get("segment_interval_ms", cfg.get("segment_interval_ms", 0))),
                    "concurrency": conc,
                    "target_chars": run.get("target_chars"),
                    "base_url": base_url,
                    "model": model,
                    "payload": deep_merge(base_payload, run.get("payload")),
                    "max_new_tokens_from_text": frame_cap.meta(),
                    "chunking": Chunker(deep_merge(base_chunking, run.get("chunking"))).meta(),
                    "plan": plan_meta(specs, granularity),
                    "voices": [v.name for v in voices],
                    "dialogues_loaded": len(dialogues),
                    "sample": {"key": sample_key, "seed": sample_seed},
                    "dialog_pool": dict(builder.pool_stats) if run.get("mode", "dialog_replay") != "fixed_text" else None,
                    "server": dict(cfg.get("server_meta") or {}, models=server_models),
                    "bench": revision,
                },
                "recorder": recorder,
                "gpu": gpu_summary,
            }
            write_jsonl(out_path, row)
            rec = recorder
            print(f"  done ok={rec['turns']['success']}/{rec['turns']['total']} "
                  f"ttfa_p95={rec['ttfa_sec']['p95']} seg_ttfa_p95={rec['segment_ttfa_sec']['p95']} "
                  f"rtf_p95={rec['segment_rtf']['p95']} stall_turns={rec['playback']['turns_with_stall_rate']} "
                  f"audio_s/s={rec['throughput']['audio_sec_per_sec']} "
                  f"finish={rec['finish_reasons'] or '-'}", flush=True)
            if i + 1 < len(runs):
                await asyncio.sleep(pause)
        print(f"\nDone: {len(runs)} profiles, {turns_done} turns in {fmt_duration(time.perf_counter() - bench_t0)} -> {out_path}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Streaming TTS load benchmark (SGLang-Omni)")
    ap.add_argument("--config", required=True, type=Path)
    ap.add_argument("--skip-warmup", action="store_true", help="server already warmed (e.g. by warmup.py)")
    args = ap.parse_args()
    cfg_path = args.config.expanduser().resolve()
    asyncio.run(run_benchmark(load_yaml(cfg_path), cfg_path, skip_warmup=args.skip_warmup))


if __name__ == "__main__":
    main()
