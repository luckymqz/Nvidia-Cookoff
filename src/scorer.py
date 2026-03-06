"""Cosmos Reason 2 scoring module.

Sends sampled video frames to the NVIDIA Cosmos Reason 2 model and parses a
structured physical-plausibility score together with a rejection reason.

Mock mode (``COSMOS_MOCK=true`` or ``api_key="mock"``) returns deterministic
fake scores so the full pipeline can be exercised without a real API key.
"""

from __future__ import annotations

import json
import logging
import os
import random
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# NVIDIA NIM endpoint for Cosmos Reason 2
# ---------------------------------------------------------------------------
_NVIDIA_BASE_URL = "https://integrate.api.nvidia.com/v1"
_COSMOS_MODEL = "nvidia/cosmos-reason1-7b"

# ---------------------------------------------------------------------------
# Structured prompt
# ---------------------------------------------------------------------------
_SYSTEM_PROMPT = """\
You are a physical-plausibility evaluator for synthetic robot-manipulation videos.
Your task is to critically analyse frames from a robot training video and assess
whether the depicted physics, motion, and contact interactions are realistic.

You MUST respond with valid JSON only — no prose outside the JSON block.

Response schema:
{
  "overall_score": <float 0.0–1.0>,
  "motion_realism": <float 0.0–1.0>,
  "contact_physics": <float 0.0–1.0>,
  "kinematic_consistency": <float 0.0–1.0>,
  "rejection_reason": <string | null>,
  "observations": [<string>, ...]
}

Scoring rubric:
- 1.0  Perfect physical plausibility — suitable for robot training.
- 0.7–0.99  Minor artefacts; acceptable for most training pipelines.
- 0.4–0.69  Noticeable implausibility; borderline; flag for review.
- 0.0–0.39  Severe physics violations; reject from training set.

"rejection_reason": concise description of the most critical issue, or null if
the video passes.
"observations": up to five short bullet-point observations supporting the score.
"""

_USER_PROMPT_TEMPLATE = """\
Evaluate the following {n_frames} uniformly-sampled frames from a synthetic
robot-manipulation video named "{filename}".

The frames are provided in temporal order (first → last).
"""


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------


@dataclass
class PlausibilityScore:
    """Parsed output from Cosmos Reason 2 for a single video."""

    overall_score: float
    motion_realism: float
    contact_physics: float
    kinematic_consistency: float
    rejection_reason: Optional[str]
    observations: List[str] = field(default_factory=list)
    # Raw model response for debugging
    raw_response: str = ""
    # Whether this score came from mock mode
    is_mock: bool = False

    @property
    def passed(self) -> bool:
        """True when overall_score >= the pipeline threshold (set externally)."""
        return self.rejection_reason is None

    def sub_scores(self) -> dict:
        return {
            "motion_realism": self.motion_realism,
            "contact_physics": self.contact_physics,
            "kinematic_consistency": self.kinematic_consistency,
        }


# ---------------------------------------------------------------------------
# Mock scoring (no API key required)
# ---------------------------------------------------------------------------

_MOCK_REJECTION_REASONS = [
    "Object interpenetration detected in gripper-contact frames.",
    "Robot arm exhibits hyper-extension beyond physical joint limits.",
    "Dropped object accelerates upward against gravity.",
    "Cloth simulation exhibits non-physical tunnelling through rigid body.",
    "Rigid body wobbles without applied force — unstable simulation.",
]

_MOCK_GOOD_OBSERVATIONS = [
    "Smooth, continuous end-effector trajectory observed.",
    "Gripper opens and closes with consistent angular velocity.",
    "Object remains stable on surface between manipulation steps.",
    "No visible clipping or interpenetration artefacts.",
    "Shadow directions are consistent with a single light source.",
]

_MOCK_BAD_OBSERVATIONS = [
    "Frame 3 shows object passing through table surface.",
    "Arm joint angle exceeds plausible human-designed range.",
    "Object velocity discontinuity visible between frames 5 and 6.",
    "Unexpected object teleportation between frames 2 and 3.",
    "Physical contact between gripper and object appears floating.",
]


def _mock_score(filename: str, seed: Optional[int] = None) -> PlausibilityScore:
    """Return a deterministic mock score derived from the filename."""
    rng = random.Random(seed if seed is not None else hash(filename) & 0xFFFFFFFF)

    # ~70 % of videos pass in mock mode
    passing = rng.random() > 0.30

    if passing:
        overall = round(rng.uniform(0.70, 1.00), 3)
        motion = round(rng.uniform(0.70, 1.00), 3)
        contact = round(rng.uniform(0.70, 1.00), 3)
        kinematic = round(rng.uniform(0.70, 1.00), 3)
        rejection_reason = None
        observations = rng.sample(_MOCK_GOOD_OBSERVATIONS, k=min(3, len(_MOCK_GOOD_OBSERVATIONS)))
    else:
        overall = round(rng.uniform(0.10, 0.60), 3)
        motion = round(rng.uniform(0.10, 0.70), 3)
        contact = round(rng.uniform(0.10, 0.60), 3)
        kinematic = round(rng.uniform(0.10, 0.60), 3)
        rejection_reason = rng.choice(_MOCK_REJECTION_REASONS)
        observations = rng.sample(_MOCK_BAD_OBSERVATIONS, k=min(3, len(_MOCK_BAD_OBSERVATIONS)))

    return PlausibilityScore(
        overall_score=overall,
        motion_realism=motion,
        contact_physics=contact,
        kinematic_consistency=kinematic,
        rejection_reason=rejection_reason,
        observations=observations,
        raw_response="<mock>",
        is_mock=True,
    )


# ---------------------------------------------------------------------------
# Real API scoring
# ---------------------------------------------------------------------------


def _build_messages(filename: str, frames_b64: List[str]) -> List[dict]:
    """Construct the OpenAI-compatible messages payload for Cosmos Reason 2."""
    content: List[dict] = [
        {
            "type": "text",
            "text": _USER_PROMPT_TEMPLATE.format(
                n_frames=len(frames_b64), filename=filename
            ),
        }
    ]

    for i, b64 in enumerate(frames_b64):
        content.append(
            {
                "type": "image_url",
                "image_url": {
                    "url": f"data:image/jpeg;base64,{b64}",
                    "detail": "low",
                },
            }
        )
        content.append({"type": "text", "text": f"[Frame {i + 1}]"})

    return [
        {"role": "system", "content": _SYSTEM_PROMPT},
        {"role": "user", "content": content},
    ]


def _parse_response(raw: str) -> PlausibilityScore:
    """Extract and validate the JSON payload from the model's raw response."""
    # Strip markdown code fences if present
    cleaned = re.sub(r"```(?:json)?", "", raw, flags=re.IGNORECASE).strip()
    # Extract first {...} block
    match = re.search(r"\{.*\}", cleaned, re.DOTALL)
    if not match:
        raise ValueError(f"No JSON object found in model response:\n{raw[:400]}")

    data = json.loads(match.group())

    def _clamp(v, lo=0.0, hi=1.0) -> float:
        return max(lo, min(hi, float(v)))

    return PlausibilityScore(
        overall_score=_clamp(data.get("overall_score", 0.5)),
        motion_realism=_clamp(data.get("motion_realism", 0.5)),
        contact_physics=_clamp(data.get("contact_physics", 0.5)),
        kinematic_consistency=_clamp(data.get("kinematic_consistency", 0.5)),
        rejection_reason=data.get("rejection_reason") or None,
        observations=list(data.get("observations", [])),
        raw_response=raw,
        is_mock=False,
    )


# ---------------------------------------------------------------------------
# Public scorer class
# ---------------------------------------------------------------------------


class CosmosScorer:
    """Wraps the Cosmos Reason 2 API (or mock) to score robot videos.

    Args:
        api_key: NVIDIA API key.  Pass ``"mock"`` (or set env var
            ``COSMOS_MOCK=true``) to use deterministic mock scoring.
        model: Model identifier on the NVIDIA NIM endpoint.
        max_retries: Number of retries on transient API failures.
        retry_delay: Base delay (seconds) between retries (exponential back-off).
        timeout: HTTP timeout in seconds.
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: str = _COSMOS_MODEL,
        max_retries: int = 3,
        retry_delay: float = 2.0,
        timeout: float = 120.0,
    ):
        # Resolve API key
        resolved_key = api_key or os.environ.get("NVIDIA_API_KEY", "")
        mock_env = os.environ.get("COSMOS_MOCK", "").lower() in ("1", "true", "yes")

        self._mock = resolved_key.lower() == "mock" or mock_env or not resolved_key
        self._model = model
        self._max_retries = max_retries
        self._retry_delay = retry_delay
        self._timeout = timeout
        self._client = None

        if not self._mock:
            try:
                from openai import OpenAI  # lazy import

                self._client = OpenAI(
                    base_url=_NVIDIA_BASE_URL,
                    api_key=resolved_key,
                    timeout=timeout,
                )
            except ImportError as exc:
                raise ImportError(
                    "openai package is required for real API calls. "
                    "Install it with: pip install openai"
                ) from exc

        mode = "MOCK" if self._mock else f"API ({model})"
        logger.info("CosmosScorer initialised in %s mode", mode)

    @property
    def is_mock(self) -> bool:
        return self._mock

    def score(self, filename: str, frames_b64: List[str]) -> PlausibilityScore:
        """Score a single video given its pre-extracted frames.

        Args:
            filename: Original filename (used in the prompt and mock seed).
            frames_b64: Base-64 JPEG frames (as returned by
                :func:`video_utils.extract_frames`).

        Returns:
            :class:`PlausibilityScore` with all sub-scores populated.
        """
        if self._mock:
            # Simulate a short processing delay for realism
            time.sleep(0.05)
            return _mock_score(filename)

        messages = _build_messages(filename, frames_b64)

        last_exc: Optional[Exception] = None
        for attempt in range(self._max_retries):
            try:
                response = self._client.chat.completions.create(
                    model=self._model,
                    messages=messages,
                    temperature=0.2,
                    max_tokens=512,
                )
                raw = response.choices[0].message.content or ""
                return _parse_response(raw)

            except Exception as exc:  # noqa: BLE001
                last_exc = exc
                wait = self._retry_delay * (2 ** attempt)
                logger.warning(
                    "Cosmos API call failed (attempt %d/%d): %s — retrying in %.1fs",
                    attempt + 1,
                    self._max_retries,
                    exc,
                    wait,
                )
                time.sleep(wait)

        raise RuntimeError(
            f"Cosmos API failed after {self._max_retries} attempts"
        ) from last_exc
