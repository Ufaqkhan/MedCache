#!/usr/bin/env python3
"""Run WAN2.1 ``generate.py`` over an evaluation jsonl (one sample per line).

The Cosmos models read the jsonl files directly (``-i prompts.jsonl``). WAN2.1
generates one sample per call, so this script calls ``Models/WAN2.1/generate.py``
once per line with the sample's prompt, seed and (for Image2World) input image.
Everything after ``--`` is passed to ``generate.py`` unchanged. Samples whose
video already exists are skipped, so an interrupted run can be resumed.

  python Evaluation/run_wan.py --samples Evaluation/Med-VBench/prompts.jsonl \
      --output_dir outputs/wan_t2v_medcache -- \
      --task t2v-14B --size 1280*720 --ckpt_dir ./Wan2.1-T2V-14B --medcache_enabled
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

GENERATE = Path(__file__).resolve().parents[1] / "Models" / "WAN2.1" / "generate.py"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--samples", type=Path, required=True, help="evaluation jsonl")
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("generate_args", nargs=argparse.REMAINDER, help="-- followed by generate.py flags")
    args = parser.parse_args()
    extra = args.generate_args[1:] if args.generate_args[:1] == ["--"] else args.generate_args

    args.output_dir.mkdir(parents=True, exist_ok=True)
    samples = [json.loads(line) for line in args.samples.read_text().splitlines() if line.strip()]
    for index, sample in enumerate(samples, 1):
        save_file = args.output_dir / f"{sample['name']}.mp4"
        if save_file.exists():
            continue
        command = [sys.executable, str(GENERATE), *extra, "--prompt", sample["prompt"],
                   "--base_seed", str(sample.get("seed", 0)), "--save_file", str(save_file)]
        if sample.get("input_path"):
            command += ["--image", str((args.samples.parent / sample["input_path"]).resolve())]
        print(f"[{index}/{len(samples)}] {sample['name']}", flush=True)
        subprocess.run(command, check=True, cwd=GENERATE.parent)


if __name__ == "__main__":
    main()
