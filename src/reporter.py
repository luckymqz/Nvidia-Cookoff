"""Output report generation.

Produces:
 - results.json  — full structured output
 - results.csv   — tabular summary
 - report.txt    — human-readable text summary
"""

from __future__ import annotations

import csv
import json
import logging
import textwrap
from datetime import datetime, timezone
from pathlib import Path
from typing import List

from .pipeline import VideoResult

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# JSON report
# ---------------------------------------------------------------------------


def write_json(results: List[VideoResult], output_dir: Path) -> Path:
    """Write a full JSON report to *output_dir/results.json*."""
    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / "results.json"

    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "total_videos": len(results),
        "accepted": sum(1 for r in results if r.accepted),
        "rejected": sum(1 for r in results if not r.accepted),
        "threshold": results[0].threshold if results else None,
        "mock_mode": any(r.score and r.score.is_mock for r in results),
        "videos": [r.to_dict() for r in results],
    }

    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    logger.info("JSON report written to %s", out_path)
    return out_path


# ---------------------------------------------------------------------------
# CSV report
# ---------------------------------------------------------------------------

_CSV_FIELDS = [
    "filename",
    "accepted",
    "overall_score",
    "threshold",
    "motion_realism",
    "contact_physics",
    "kinematic_consistency",
    "rejection_reason",
    "duration_s",
    "fps",
    "resolution",
    "file_size_mb",
    "is_mock",
    "error",
]


def write_csv(results: List[VideoResult], output_dir: Path) -> Path:
    """Write a tabular CSV report to *output_dir/results.csv*."""
    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / "results.csv"

    with out_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=_CSV_FIELDS, extrasaction="ignore")
        writer.writeheader()
        for r in results:
            row = r.to_dict()
            # Flatten observations list → semicolon-separated string
            row["observations"] = "; ".join(row.get("observations") or [])
            writer.writerow(row)

    logger.info("CSV report written to %s", out_path)
    return out_path


# ---------------------------------------------------------------------------
# Human-readable text summary
# ---------------------------------------------------------------------------


def write_text_report(results: List[VideoResult], output_dir: Path) -> Path:
    """Write a human-readable summary to *output_dir/report.txt*."""
    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / "report.txt"

    total = len(results)
    accepted = [r for r in results if r.accepted]
    rejected = [r for r in results if not r.accepted]
    errors = [r for r in results if r.error]

    if total:
        scores = [r.overall_score for r in results if r.score]
        avg_score = sum(scores) / len(scores) if scores else 0.0
        min_score = min(scores) if scores else 0.0
        max_score = max(scores) if scores else 0.0
    else:
        avg_score = min_score = max_score = 0.0

    threshold = results[0].threshold if results else 0.0
    mock_mode = any(r.score and r.score.is_mock for r in results)

    lines = [
        "=" * 70,
        "CosmosFilter — Physical Plausibility Filter Report",
        "=" * 70,
        f"Generated : {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}",
        f"Mode      : {'MOCK (demo)' if mock_mode else 'LIVE API'}",
        f"Threshold : {threshold:.2f}",
        "",
        "── Summary ─────────────────────────────────────────────────────────",
        f"  Total videos   : {total}",
        f"  Accepted       : {len(accepted)}  ({100*len(accepted)/total:.1f}%)" if total else "  Accepted       : 0",
        f"  Rejected       : {len(rejected)}  ({100*len(rejected)/total:.1f}%)" if total else "  Rejected       : 0",
        f"  Errors         : {len(errors)}",
        "",
        f"  Score avg / min / max : {avg_score:.3f} / {min_score:.3f} / {max_score:.3f}",
        "",
    ]

    if accepted:
        lines += [
            "── Accepted Videos ─────────────────────────────────────────────────",
        ]
        for r in sorted(accepted, key=lambda x: x.overall_score, reverse=True):
            lines.append(f"  ✓ {r.filename:<45} score={r.overall_score:.3f}")
        lines.append("")

    if rejected:
        lines += [
            "── Rejected Videos ─────────────────────────────────────────────────",
        ]
        for r in sorted(rejected, key=lambda x: x.overall_score):
            reason = r.rejection_reason or "unknown"
            reason_wrapped = textwrap.fill(reason, width=55, subsequent_indent=" " * 52)
            lines.append(
                f"  ✗ {r.filename:<45} score={r.overall_score:.3f}"
            )
            lines.append(f"    Reason: {reason_wrapped}")
        lines.append("")

    if errors:
        lines += [
            "── Processing Errors ───────────────────────────────────────────────",
        ]
        for r in errors:
            lines.append(f"  ! {r.filename}: {r.error}")
        lines.append("")

    lines.append("=" * 70)

    out_path.write_text("\n".join(lines), encoding="utf-8")
    logger.info("Text report written to %s", out_path)
    return out_path


# ---------------------------------------------------------------------------
# Convenience: write all reports at once
# ---------------------------------------------------------------------------


def write_all_reports(results: List[VideoResult], output_dir: Path) -> dict:
    """Write JSON, CSV, and text reports; return a dict of {name: path}."""
    return {
        "json": write_json(results, output_dir),
        "csv": write_csv(results, output_dir),
        "text": write_text_report(results, output_dir),
    }
