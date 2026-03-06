"""Utilities for loading and pre-processing robot video files."""

from __future__ import annotations

import base64
import logging
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

import cv2
import numpy as np

logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}


@dataclass
class VideoMeta:
    """Metadata extracted from a video file."""

    path: Path
    duration_s: float
    fps: float
    width: int
    height: int
    total_frames: int
    file_size_bytes: int = 0

    @property
    def filename(self) -> str:
        return self.path.name

    @property
    def file_size_mb(self) -> float:
        return self.file_size_bytes / (1024 * 1024)


@dataclass
class VideoSample:
    """A video file together with extracted frames ready for the API."""

    meta: VideoMeta
    # Base-64 encoded JPEG frames (uniform temporal sample)
    frames_b64: List[str] = field(default_factory=list)


def discover_videos(folder: Path) -> List[Path]:
    """Return all supported video files found recursively under *folder*."""
    if not folder.is_dir():
        raise FileNotFoundError(f"Input directory not found: {folder}")

    videos = []
    for ext in SUPPORTED_EXTENSIONS:
        videos.extend(folder.rglob(f"*{ext}"))
        videos.extend(folder.rglob(f"*{ext.upper()}"))

    videos = sorted(set(videos))
    logger.info("Discovered %d video(s) in %s", len(videos), folder)
    return videos


def load_video_meta(path: Path) -> VideoMeta:
    """Extract basic metadata from *path* using OpenCV."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {path}")

    try:
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        duration_s = total_frames / fps if fps > 0 else 0.0
        file_size = path.stat().st_size
    finally:
        cap.release()

    return VideoMeta(
        path=path,
        duration_s=duration_s,
        fps=fps,
        width=width,
        height=height,
        total_frames=total_frames,
        file_size_bytes=file_size,
    )


def extract_frames(
    path: Path,
    num_frames: int = 8,
    max_dim: int = 512,
    jpeg_quality: int = 85,
) -> List[str]:
    """Sample *num_frames* evenly from the video and return them as base-64 JPEG strings.

    Args:
        path: Path to the video file.
        num_frames: How many frames to sample.
        max_dim: Resize frames so the longer edge is at most *max_dim* pixels.
        jpeg_quality: JPEG encoding quality (1–100).

    Returns:
        List of base-64-encoded JPEG strings.
    """
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {path}")

    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total == 0:
        cap.release()
        raise RuntimeError(f"Video has no frames: {path}")

    # Choose frame indices spread evenly across the video
    if total <= num_frames:
        indices = list(range(total))
    else:
        step = total / num_frames
        indices = [int(step * i + step / 2) for i in range(num_frames)]

    frames_b64: List[str] = []
    encode_params = [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality]

    try:
        for idx in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ret, frame = cap.read()
            if not ret:
                logger.warning("Could not read frame %d from %s, skipping", idx, path)
                continue

            # Resize to max_dim on the longer edge
            h, w = frame.shape[:2]
            if max(h, w) > max_dim:
                scale = max_dim / max(h, w)
                frame = cv2.resize(
                    frame,
                    (int(w * scale), int(h * scale)),
                    interpolation=cv2.INTER_AREA,
                )

            # Encode to JPEG bytes then base-64
            ret, buf = cv2.imencode(".jpg", frame, encode_params)
            if not ret:
                logger.warning("JPEG encoding failed for frame %d of %s", idx, path)
                continue

            frames_b64.append(base64.b64encode(buf.tobytes()).decode("utf-8"))
    finally:
        cap.release()

    return frames_b64


def load_video_sample(
    path: Path,
    num_frames: int = 8,
    max_dim: int = 512,
) -> VideoSample:
    """Load metadata and sampled frames for a single video."""
    meta = load_video_meta(path)
    frames_b64 = extract_frames(path, num_frames=num_frames, max_dim=max_dim)
    return VideoSample(meta=meta, frames_b64=frames_b64)


def frames_to_grid(frames_b64: List[str], cols: int = 4) -> Optional[np.ndarray]:
    """Decode base-64 frames and arrange them in a grid image (RGB)."""
    if not frames_b64:
        return None

    imgs = []
    for b64 in frames_b64:
        buf = np.frombuffer(base64.b64decode(b64), dtype=np.uint8)
        img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        if img is not None:
            imgs.append(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))

    if not imgs:
        return None

    rows = math.ceil(len(imgs) / cols)
    h, w = imgs[0].shape[:2]
    grid = np.zeros((rows * h, cols * w, 3), dtype=np.uint8)

    for i, img in enumerate(imgs):
        r, c = divmod(i, cols)
        rh = img.shape[0]
        rw = img.shape[1]
        grid[r * h: r * h + rh, c * w: c * w + rw] = img

    return grid
