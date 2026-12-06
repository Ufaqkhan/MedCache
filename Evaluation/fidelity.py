#!/usr/bin/env python3
"""Same-seed fidelity of cached videos: PSNR and SSIM against the uncached videos.

Videos are paired by file name, so generate both folders from the same prompts,
inputs and seeds. Metrics are computed with FFmpeg's ``psnr`` and ``ssim``
filters (average over all frames), as in the paper.

  python fidelity.py --reference outputs/baseline --candidate outputs/medcache [--csv fidelity.csv]
"""

from __future__ import annotations

import argparse
import csv
import re
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

PATTERNS = {"psnr": re.compile(r"average:([0-9.]+|inf)"), "ssim": re.compile(r"All:([0-9.]+)")}


def ffmpeg_metric(candidate: Path, reference: Path, metric: str) -> float:
    result = subprocess.run(
        ["ffmpeg", "-v", "info", "-threads", "1", "-i", str(candidate), "-i", str(reference),
         "-lavfi", metric, "-f", "null", "-"],
        check=True, capture_output=True, text=True,
    )
    match = PATTERNS[metric].search(result.stderr)
    if match is None:
        raise RuntimeError(f"could not parse the {metric} of {candidate}")
    return float(match.group(1))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--reference", type=Path, required=True, help="folder of uncached videos")
    parser.add_argument("--candidate", type=Path, required=True, help="folder of cached videos")
    parser.add_argument("--csv", type=Path, help="write per-video metrics to this file")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    pairs = []
    for candidate in sorted(args.candidate.glob("*.mp4")):
        reference = args.reference / candidate.name
        if not reference.exists():
            raise FileNotFoundError(f"no uncached video for {candidate.name} in {args.reference}")
        pairs.append((candidate, reference))
    if not pairs:
        raise SystemExit(f"no .mp4 files in {args.candidate}")

    def evaluate(pair: tuple[Path, Path]) -> dict:
        candidate, reference = pair
        return {"video": candidate.name, **{m: ffmpeg_metric(candidate, reference, m) for m in PATTERNS}}

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(evaluate, pairs))
    if args.csv:
        with args.csv.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["video", *PATTERNS])
            writer.writeheader()
            writer.writerows(rows)
    psnr = sum(r["psnr"] for r in rows) / len(rows)
    ssim = sum(r["ssim"] for r in rows) / len(rows)
    print(f"{len(rows)} videos | PSNR {psnr:.2f} dB | SSIM {ssim:.4f}")


if __name__ == "__main__":
    main()
