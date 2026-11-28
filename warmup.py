#!/usr/bin/env python3
"""
Warm up a freshly started SGLang-Omni TTS server with the same config as the bench.

Runs only the bench warmup (voice priming -> concurrency ramp over the transports and
text lengths used in `runs` -> rounds at the top level until p50 segment TTFA settles)
and writes nothing. Afterwards run the bench with --skip-warmup.

  python warmup.py --config bench.s2pro.example.yaml
  python bench.py  --config bench.s2pro.example.yaml --skip-warmup
"""

from __future__ import annotations

import argparse
import asyncio
from pathlib import Path

import bench


def main() -> None:
    ap = argparse.ArgumentParser(description="Warm up an SGLang-Omni TTS server")
    ap.add_argument("--config", required=True, type=Path, help="bench config (same file as for bench.py)")
    ap.add_argument("--levels", type=str, default=None, help="concurrency levels, e.g. 1,8,32,64 (default: from runs)")
    ap.add_argument("--max-rounds", type=int, default=None, help="max stabilization rounds at the top level")
    ap.add_argument("--no-stable", action="store_true", help="skip the stabilization phase")
    args = ap.parse_args()

    cfg_path = args.config.expanduser().resolve()
    cfg = bench.load_yaml(cfg_path)
    warm = cfg.get("warmup") if isinstance(cfg.get("warmup"), dict) else {}
    warm["enabled"] = True
    if args.levels:
        warm["concurrency_levels"] = [int(x) for x in args.levels.split(",") if x.strip()]
    if args.max_rounds is not None:
        warm["max_stable_rounds"] = args.max_rounds
    if args.no_stable:
        warm["until_stable"] = False
    cfg["warmup"] = warm
    asyncio.run(bench.run_benchmark(cfg, cfg_path, warmup_only=True))


if __name__ == "__main__":
    main()
