#!/usr/bin/env python3
"""Generate synthetic sample MP4 videos for demo / testing purposes.

Each video renders a simple coloured rectangle (simulating a robot arm) moving
across a white canvas.  No real robot footage is needed to exercise the pipeline.

Usage:
    python make_sample_videos.py [--output ./sample_videos] [--count 10]
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import cv2
import numpy as np


def make_video(path: Path, seed: int = 0, fps: int = 15, duration_s: float = 2.0) -> None:
    """Generate a simple synthetic robot-arm video."""
    rng = random.Random(seed)
    h, w = 240, 320
    total_frames = int(fps * duration_s)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, fps, (w, h))

    # Robot arm colour
    arm_color = (
        rng.randint(50, 200),
        rng.randint(50, 200),
        rng.randint(50, 200),
    )
    # Object colour
    obj_color = (
        rng.randint(150, 255),
        rng.randint(50, 150),
        rng.randint(50, 150),
    )

    for t in range(total_frames):
        frame = np.ones((h, w, 3), dtype=np.uint8) * 240  # light grey background

        progress = t / max(total_frames - 1, 1)

        # Arm: horizontal bar sweeping down
        arm_y = int(30 + progress * (h - 60))
        cv2.rectangle(frame, (20, arm_y - 6), (w - 20, arm_y + 6), arm_color, -1)

        # Object: small square moving right
        obj_x = int(20 + progress * (w - 60))
        obj_y = h - 50
        cv2.rectangle(
            frame, (obj_x, obj_y), (obj_x + 30, obj_y + 30), obj_color, -1
        )

        # Add a bit of noise
        noise = np.random.randint(-5, 5, frame.shape, dtype=np.int16)
        frame = np.clip(frame.astype(np.int16) + noise, 0, 255).astype(np.uint8)

        writer.write(frame)

    writer.release()


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate sample robot videos")
    parser.add_argument("--output", default="./sample_videos", type=Path)
    parser.add_argument("--count", default=10, type=int)
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)

    names = [
        "cube_pick_place",
        "bottle_grasp",
        "stack_blocks",
        "drawer_open",
        "pour_liquid",
        "wipe_table",
        "push_object",
        "peg_insert",
        "door_handle",
        "assembly_task",
    ]

    for i in range(args.count):
        name = names[i % len(names)]
        suffix = f"_{i // len(names)}" if i >= len(names) else ""
        fname = args.output / f"{name}{suffix}.mp4"
        make_video(fname, seed=i)
        print(f"  Created {fname}")

    print(f"\nGenerated {args.count} sample video(s) in {args.output}")


if __name__ == "__main__":
    main()
