#!/usr/bin/env python3
"""Summarize VBench results as reported in the paper: IQ, SC, BC, MS and Total.

Run VBench (https://github.com/Vchitect/VBench) on a folder of generated videos first:

  vbench evaluate --videos_path outputs/medcache --mode custom_input \
      --dimension "imaging_quality subject_consistency background_consistency motion_smoothness" \
      --output_path evaluation/medcache

then summarize one or more result files:

  python vbench_total.py evaluation/medcache/*_eval_results.json

Total is the mean of the four dimensions. Imaging quality is reported on [0, 1].
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

DIMENSIONS = {
    "imaging_quality": "IQ",
    "subject_consistency": "SC",
    "background_consistency": "BC",
    "motion_smoothness": "MS",
}


def summarize(path: Path) -> dict[str, float]:
    results = json.loads(path.read_text())
    missing = [name for name in DIMENSIONS if name not in results]
    if missing:
        raise KeyError(f"{path}: missing VBench dimension(s) {', '.join(missing)}")
    scores = {}
    for name, short in DIMENSIONS.items():
        score = float(results[name][0])
        scores[short] = score / 100.0 if score > 1.0 else score  # some VBench versions report IQ in [0, 100]
    scores["Total"] = sum(scores[short] for short in DIMENSIONS.values()) / len(DIMENSIONS)
    scores["videos"] = len(results["imaging_quality"][1])
    return scores


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("results", type=Path, nargs="+", help="VBench *_eval_results.json file(s)")
    parser.add_argument("--json", type=Path, help="also write the table to this JSON file")
    args = parser.parse_args()

    rows = {str(path): summarize(path) for path in args.results}
    header = ["IQ", "SC", "BC", "MS", "Total"]
    width = max(len(name) for name in rows)
    print(f"{'results':<{width}}  " + "  ".join(f"{h:>6}" for h in header) + "  videos")
    for name, scores in rows.items():
        print(f"{name:<{width}}  " + "  ".join(f"{scores[h]:6.3f}" for h in header) + f"  {scores['videos']:6d}")
    if args.json:
        args.json.write_text(json.dumps(rows, indent=2) + "\n")


if __name__ == "__main__":
    main()
