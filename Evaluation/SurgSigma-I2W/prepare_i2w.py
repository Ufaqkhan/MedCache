#!/usr/bin/env python3
"""Build the 300-sample Image2World evaluation set used in the paper.

The samples are the conditional surgical video generation annotations (task 17)
of SurgSigma on the CholecT50 subset. Each sample pairs the CholecT50 frame at
the start of the annotated clip with the annotation text as prompt. Samples are
drawn deterministically: allocated to videos in proportion to their number of
annotations, then evenly spaced within each video.

Neither dataset is redistributed here. Download them first:
  * SurgSigma annotations (SurgSigma_v0.1_T50subset.json):
    https://huggingface.co/datasets/SurgSigma/SurgSigma-DB
  * CholecT50 frames (videos/VIDxx/xxxxxx.png): https://github.com/CAMMA-public/cholect50

Usage:
  python prepare_i2w.py --surgsigma_json SurgSigma_v0.1_T50subset.json \
      --cholect50_root CholecT50 --output_dir data/i2w

Writes ``<output_dir>/frames/<name>.png`` and ``<output_dir>/i2w.jsonl``, one
Cosmos Image2World sample per line with the sampling settings of the paper
(seed 0, guidance 7, 93 frames, 432x768). Pass the jsonl to the Cosmos
inference scripts with ``-i``.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
from collections import defaultdict
from pathlib import Path

TASK_TYPE = 17  # conditional surgical video generation
SOURCE_FPS = 25  # SurgSigma time steps are frame indices of the 25 fps source videos
PROMPT_PREFIX = "real surgery scene: "
NEGATIVE_PROMPT = (
    "The video contains poor surgical or medical visual quality, including blurry or "
    "out-of-focus endoscopic or laparoscopic footage, motion blur during instrument "
    "manipulation, overexposed surgical lighting or lens glare, underexposed and "
    "shadowed operative fields, unrealistic tissue appearance, incorrect anatomical "
    "structures, distorted organ textures, pixelated or low-resolution medical imagery, "
    "grainy or noisy frames, color banding, washed-out blood or tissue tones, "
    "over-saturated or unnatural tissue colors, static frames with no meaningful "
    "clinical motion, shaky or unstable camera movement, choppy or jerky instrument "
    "motion, low frame rate causing temporal artifacts, visual flickering, unnatural "
    "scene transitions, duplicate or frozen frames, watermarks, text overlays, "
    "non-sterile or non-clinical environments, and any visually unconvincing or "
    "medically inaccurate content."
)


def video_numbers(videos: list[dict]) -> dict[int, int]:
    """SurgSigma video id -> CholecT50 video number (``.../vid05.mp4`` -> 5)."""
    numbers = {}
    for video in videos:
        match = re.search(r"vid(\d+)", video["video path"])
        if match:
            numbers[video["id"]] = int(match.group(1))
    return numbers


def frame_index(images: list[dict]) -> tuple[dict[int, set[int]], dict[int, str]]:
    """Frames listed in SurgSigma per video number, and the video directory name used there."""
    frames: dict[int, set[int]] = defaultdict(set)
    directories: dict[int, str] = {}
    for image in images:
        parts = image["image path"].split("/")
        if len(parts) < 4:
            continue
        match = re.search(r"VID(\d+)", parts[2])
        if not match:
            continue
        number = int(match.group(1))
        frames[number].add(int(parts[3].replace(".png", "")))
        directories.setdefault(number, parts[2])
    return frames, directories


def allocate(counts: dict[int, int], total_samples: int) -> dict[int, int]:
    """Samples per video, proportional to its number of annotations and summing to ``total_samples``."""
    total = sum(counts.values())
    videos = sorted(counts)
    allocation = {v: min(max(1, round(counts[v] / total * total_samples)), counts[v]) for v in videos}
    current = sum(allocation.values())
    if current > total_samples:
        for v in sorted(videos, key=lambda v: -allocation[v]):
            if current <= total_samples:
                break
            reduce = min(allocation[v] - 1, current - total_samples)
            allocation[v] -= reduce
            current -= reduce
    elif current < total_samples:
        for v in sorted(videos, key=lambda v: -(counts[v] - allocation[v])):
            if current >= total_samples:
                break
            add = min(counts[v] - allocation[v], total_samples - current)
            allocation[v] += add
            current += add
    return allocation


def select(by_video: dict[int, list[dict]], total_samples: int) -> list[dict]:
    allocation = allocate({v: len(items) for v, items in by_video.items()}, total_samples)
    selected = []
    for v in sorted(by_video):
        items, n = by_video[v], allocation[v]
        if n >= len(items):
            selected.extend(items)
        else:
            step = len(items) / n
            selected.extend(items[int(i * step)] for i in range(n))
    return selected[:total_samples]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--surgsigma_json", type=Path, required=True, help="SurgSigma_v0.1_T50subset.json")
    parser.add_argument("--cholect50_root", type=Path, required=True, help="CholecT50 root (contains videos/)")
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--num_samples", type=int, default=300)
    args = parser.parse_args()

    data = json.loads(args.surgsigma_json.read_text())
    numbers = video_numbers(data["videos"])
    frames, directories = frame_index(data["images"])

    by_video: dict[int, list[dict]] = defaultdict(list)
    for anno in data["annos"]:
        if TASK_TYPE not in anno.get("task type", []):
            continue
        number = numbers.get(anno["videos"][0])
        if number is None or not frames.get(number):
            continue
        target = anno["time step"][0][0] // SOURCE_FPS  # CholecT50 frames are sampled at 1 fps
        frame = min(frames[number], key=lambda f: abs(f - target))
        by_video[number].append({"anno": anno, "video": number, "frame": frame})

    selected = select(by_video, args.num_samples)
    frames_dir = args.output_dir / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    missing = []
    with (args.output_dir / "i2w.jsonl").open("w") as out:
        for index, sample in enumerate(selected):
            name = f"{index:05d}"
            number, frame = sample["video"], sample["frame"]
            candidates = [directories[number], f"VID{number:02d}", f"VID{number}"]
            source = next(
                (p for d in candidates if (p := args.cholect50_root / "videos" / d / f"{frame:06d}.png").exists()),
                None,
            )
            if source is None:
                missing.append(f"VID{number:02d}/{frame:06d}.png")
            else:
                shutil.copy2(source, frames_dir / f"{name}.png")
            entry = {
                "inference_type": "image2world",
                "name": name,
                "prompt": PROMPT_PREFIX + sample["anno"].get("question", ""),
                "negative_prompt": NEGATIVE_PROMPT,
                "input_path": f"frames/{name}.png",
                "seed": 0,
                "guidance": 7,
                "num_output_frames": 93,
                "resolution": "432,768",
            }
            out.write(json.dumps(entry) + "\n")

    print(f"{len(selected)} samples from {len(by_video)} videos -> {args.output_dir / 'i2w.jsonl'}")
    if missing:
        print(f"warning: {len(missing)} frames not found under {args.cholect50_root}, e.g. {missing[:3]}")


if __name__ == "__main__":
    main()
