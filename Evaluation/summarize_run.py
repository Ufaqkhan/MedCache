#!/usr/bin/env python3
"""Latency, reuse and speedup of a run folder.

Every integration writes ``<name>_latency.json`` next to each video, and
``<name>_medcache.json`` when MedCache is enabled. This script averages them
and, given the uncached run, reports the speedup (ratio of mean latencies over
the samples both runs share).

  python summarize_run.py outputs/medcache --baseline outputs/baseline
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def latencies(folder: Path) -> dict[str, float]:
    values = {}
    for path in sorted(folder.glob("*_latency.json")):
        record = json.loads(path.read_text())
        values[record["sample_name"] or path.name[: -len("_latency.json")]] = float(record["latency_seconds"])
    if not values:
        raise SystemExit(f"no *_latency.json files in {folder}")
    return values


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("run", type=Path, help="output folder of the run")
    parser.add_argument("--baseline", type=Path, help="output folder of the uncached run")
    args = parser.parse_args()

    run = latencies(args.run)
    print(f"{args.run}: {len(run)} samples, mean latency {sum(run.values()) / len(run):.2f} s")

    generations = [g for path in sorted(args.run.glob("*_medcache.json")) for g in json.loads(path.read_text())]
    if generations:
        reused = sum(g["reused_passes"] for g in generations)
        passes = sum(g["num_passes"] for g in generations)
        vetoes = sum(g["guard_vetoes"] for g in generations)
        print(f"MedCache: reused {reused}/{passes} network passes ({reused / passes:.1%}), guard vetoes {vetoes}")

    if args.baseline:
        base = latencies(args.baseline)
        shared = sorted(set(run) & set(base))
        if not shared:
            raise SystemExit("the two runs share no sample names")
        run_mean = sum(run[s] for s in shared) / len(shared)
        base_mean = sum(base[s] for s in shared) / len(shared)
        print(f"speedup over {args.baseline}: {base_mean / run_mean:.2f}x "
              f"({base_mean:.2f} s -> {run_mean:.2f} s on {len(shared)} shared samples)")


if __name__ == "__main__":
    main()
