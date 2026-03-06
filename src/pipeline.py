"""Core filtering pipeline.

Orchestrates video discovery → frame extraction → scoring → dataset splitting.
"""

from __future__ import annotations

import logging
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, List, Optional

from tqdm import tqdm

from .scorer import CosmosScorer, PlausibilityScore
from .video_utils import VideoMeta, VideoSample, discover_videos, load_video_sample

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Result type
# ---------------------------------------------------------------------------


@dataclass
class VideoResult:
    """Full result record for a single processed video."""

    video_path: Path
    meta: VideoMeta
    score: Optional[PlausibilityScore]
    threshold: float
    error: Optional[str] = None

    # Populated by the pipeline after scoring
    accepted: bool = False
    output_path: Optional[Path] = None

    @property
    def filename(self) -> str:
        return self.video_path.name

    @property
    def overall_score(self) -> float:
        if self.score is None:
            return 0.0
        return self.score.overall_score

    @property
    def rejection_reason(self) -> Optional[str]:
        if self.error:
            return f"Processing error: {self.error}"
        if self.score is None:
            return "No score available"
        return self.score.rejection_reason

    def to_dict(self) -> dict:
        """Serialise to a flat dict suitable for JSON / CSV output."""
        sub = self.score.sub_scores() if self.score else {}
        return {
            "filename": self.filename,
            "path": str(self.video_path),
            "accepted": self.accepted,
            "overall_score": self.overall_score,
            "threshold": self.threshold,
            "motion_realism": sub.get("motion_realism"),
            "contact_physics": sub.get("contact_physics"),
            "kinematic_consistency": sub.get("kinematic_consistency"),
            "rejection_reason": self.rejection_reason,
            "observations": self.score.observations if self.score else [],
            "duration_s": self.meta.duration_s,
            "fps": self.meta.fps,
            "resolution": f"{self.meta.width}x{self.meta.height}",
            "file_size_mb": self.meta.file_size_mb,
            "is_mock": self.score.is_mock if self.score else False,
            "error": self.error,
        }


# ---------------------------------------------------------------------------
# Pipeline configuration
# ---------------------------------------------------------------------------


@dataclass
class PipelineConfig:
    """All tunable parameters for a filter run."""

    # Filtering
    threshold: float = 0.7

    # Frame extraction
    num_frames: int = 8
    max_frame_dim: int = 512

    # API / scorer
    api_key: Optional[str] = None
    model: Optional[str] = None
    max_retries: int = 3

    # Output
    copy_accepted: bool = True   # copy accepted files to output_dir/accepted/
    copy_rejected: bool = False  # copy rejected files to output_dir/rejected/

    # Execution
    max_videos: Optional[int] = None  # truncate for quick tests


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------


class CosmosFilterPipeline:
    """End-to-end pipeline: discover → extract → score → split → report.

    Args:
        config: :class:`PipelineConfig` controlling all behaviour.
        progress_callback: Optional callable(current, total, result) called
            after each video is processed (useful for notebooks / UIs).
    """

    def __init__(
        self,
        config: PipelineConfig,
        progress_callback: Optional[Callable[[int, int, VideoResult], None]] = None,
    ):
        self.config = config
        self.progress_callback = progress_callback

        scorer_kwargs: dict = dict(
            api_key=config.api_key,
            max_retries=config.max_retries,
        )
        if config.model:
            scorer_kwargs["model"] = config.model

        self.scorer = CosmosScorer(**scorer_kwargs)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def run(self, input_dir: Path, output_dir: Path) -> List[VideoResult]:
        """Run the full pipeline.

        Args:
            input_dir: Directory containing input videos.
            output_dir: Root directory for curated output.

        Returns:
            List of :class:`VideoResult`, one per discovered video.
        """
        # Discover
        video_paths = discover_videos(input_dir)
        if not video_paths:
            logger.warning("No videos found in %s", input_dir)
            return []

        if self.config.max_videos:
            video_paths = video_paths[: self.config.max_videos]
            logger.info("Limiting run to %d video(s)", self.config.max_videos)

        # Prepare output dirs
        accepted_dir = output_dir / "accepted"
        rejected_dir = output_dir / "rejected"
        accepted_dir.mkdir(parents=True, exist_ok=True)
        if self.config.copy_rejected:
            rejected_dir.mkdir(parents=True, exist_ok=True)

        results: List[VideoResult] = []
        total = len(video_paths)

        logger.info(
            "Processing %d video(s)  |  threshold=%.2f  |  mock=%s",
            total,
            self.config.threshold,
            self.scorer.is_mock,
        )

        for i, vpath in enumerate(tqdm(video_paths, desc="Filtering videos", unit="vid")):
            result = self._process_one(vpath, accepted_dir, rejected_dir)
            results.append(result)

            if self.progress_callback:
                self.progress_callback(i + 1, total, result)

        accepted = sum(1 for r in results if r.accepted)
        logger.info(
            "Done. Accepted %d / %d video(s)  (%.1f%%)",
            accepted,
            total,
            100.0 * accepted / total if total else 0,
        )
        return results

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _process_one(
        self, vpath: Path, accepted_dir: Path, rejected_dir: Path
    ) -> VideoResult:
        """Process a single video and return its result."""
        # --- Load meta + frames ---
        try:
            sample: VideoSample = load_video_sample(
                vpath,
                num_frames=self.config.num_frames,
                max_dim=self.config.max_frame_dim,
            )
        except Exception as exc:  # noqa: BLE001
            logger.error("Failed to load %s: %s", vpath.name, exc)
            # Build a stub result so this video still appears in the report
            from .video_utils import VideoMeta
            stub_meta = VideoMeta(
                path=vpath, duration_s=0, fps=0, width=0, height=0, total_frames=0
            )
            return VideoResult(
                video_path=vpath,
                meta=stub_meta,
                score=None,
                threshold=self.config.threshold,
                accepted=False,
                error=str(exc),
            )

        # --- Score ---
        try:
            score: PlausibilityScore = self.scorer.score(
                filename=vpath.name,
                frames_b64=sample.frames_b64,
            )
        except Exception as exc:  # noqa: BLE001
            logger.error("Scoring failed for %s: %s", vpath.name, exc)
            return VideoResult(
                video_path=vpath,
                meta=sample.meta,
                score=None,
                threshold=self.config.threshold,
                accepted=False,
                error=str(exc),
            )

        # --- Accept / reject ---
        accepted = score.overall_score >= self.config.threshold
        if accepted and score.rejection_reason:
            # Model flagged an issue despite a high score — be conservative
            accepted = False
            logger.debug(
                "%s: high score (%.3f) but rejection_reason present — rejecting",
                vpath.name,
                score.overall_score,
            )

        # --- Copy to output ---
        output_path: Optional[Path] = None
        if accepted and self.config.copy_accepted:
            output_path = accepted_dir / vpath.name
            self._safe_copy(vpath, output_path)
        elif not accepted and self.config.copy_rejected:
            output_path = rejected_dir / vpath.name
            self._safe_copy(vpath, output_path)

        result = VideoResult(
            video_path=vpath,
            meta=sample.meta,
            score=score,
            threshold=self.config.threshold,
            accepted=accepted,
            output_path=output_path,
        )

        status = "ACCEPTED" if accepted else "REJECTED"
        logger.info(
            "[%s] %s — score=%.3f  reason=%s",
            status,
            vpath.name,
            score.overall_score,
            score.rejection_reason or "—",
        )
        return result

    @staticmethod
    def _safe_copy(src: Path, dst: Path) -> None:
        if dst.exists():
            logger.debug("Output already exists, overwriting: %s", dst)
        shutil.copy2(src, dst)
