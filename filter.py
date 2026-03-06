#!/usr/bin/env python3
"""CosmosFilter CLI — robot training data quality filter.

Usage examples
--------------
# Run in mock mode (no API key needed):
    python filter.py --input ./sample_videos --output ./curated --mock

# Run with a real NVIDIA API key:
    python filter.py --input ./videos --output ./curated --threshold 0.7

# Adjust frame sampling and enable rejected-video copy:
    python filter.py --input ./videos --output ./curated \\
        --threshold 0.65 --num-frames 12 --copy-rejected
"""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.table import Table
from rich import box

# Ensure the src package is importable when running from the repo root
sys.path.insert(0, str(Path(__file__).parent))

from src.pipeline import CosmosFilterPipeline, PipelineConfig
from src.reporter import write_all_reports

app = typer.Typer(
    name="cosmos-filter",
    help="Robot training data quality filter using NVIDIA Cosmos Reason 2.",
    add_completion=False,
)

console = Console()


def _setup_logging(verbose: bool) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s  %(levelname)-8s  %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )


@app.command()
def main(
    input: Path = typer.Option(
        ...,
        "--input", "-i",
        help="Directory containing input robot videos.",
        exists=True,
        file_okay=False,
        dir_okay=True,
        readable=True,
        resolve_path=True,
    ),
    output: Path = typer.Option(
        ...,
        "--output", "-o",
        help="Root directory for curated output (created if absent).",
        resolve_path=True,
    ),
    threshold: float = typer.Option(
        0.7,
        "--threshold", "-t",
        help="Minimum overall plausibility score to accept a video (0–1).",
        min=0.0,
        max=1.0,
    ),
    api_key: Optional[str] = typer.Option(
        None,
        "--api-key",
        envvar="NVIDIA_API_KEY",
        help="NVIDIA API key (or set NVIDIA_API_KEY env var). "
             "Omit to use mock mode.",
        show_default=False,
    ),
    mock: bool = typer.Option(
        False,
        "--mock",
        help="Force mock mode — no API calls, deterministic fake scores.",
        is_flag=True,
    ),
    num_frames: int = typer.Option(
        8,
        "--num-frames",
        help="Number of frames to sample per video for scoring.",
        min=1,
        max=32,
    ),
    max_frame_dim: int = typer.Option(
        512,
        "--max-frame-dim",
        help="Resize frames so the longer edge is at most this many pixels.",
        min=64,
        max=1024,
    ),
    copy_rejected: bool = typer.Option(
        False,
        "--copy-rejected",
        help="Also copy rejected videos to output/rejected/.",
        is_flag=True,
    ),
    max_videos: Optional[int] = typer.Option(
        None,
        "--max-videos",
        help="Process only the first N videos (useful for quick tests).",
    ),
    verbose: bool = typer.Option(
        False,
        "--verbose", "-v",
        help="Enable DEBUG-level logging.",
        is_flag=True,
    ),
) -> None:
    """Filter synthetic robot videos for physical plausibility."""

    _setup_logging(verbose)

    if mock:
        os.environ["COSMOS_MOCK"] = "true"
        resolved_key = "mock"
    else:
        resolved_key = api_key or os.environ.get("NVIDIA_API_KEY", "")
        if not resolved_key:
            console.print(
                "[bold yellow]No API key found.[/] Running in mock mode.\n"
                "  Pass --api-key or set NVIDIA_API_KEY to use the real API.",
                highlight=False,
            )
            resolved_key = "mock"

    config = PipelineConfig(
        threshold=threshold,
        num_frames=num_frames,
        max_frame_dim=max_frame_dim,
        api_key=resolved_key,
        copy_accepted=True,
        copy_rejected=copy_rejected,
        max_videos=max_videos,
    )

    console.rule("[bold cyan]CosmosFilter[/]")
    console.print(f"  Input      : {input}")
    console.print(f"  Output     : {output}")
    console.print(f"  Threshold  : {threshold}")
    console.print(f"  Mode       : {'[yellow]MOCK[/]' if resolved_key == 'mock' else '[green]LIVE API[/]'}")
    console.print()

    pipeline = CosmosFilterPipeline(config)

    try:
        results = pipeline.run(input_dir=input, output_dir=output)
    except Exception as exc:  # noqa: BLE001
        console.print(f"[bold red]Pipeline error:[/] {exc}")
        raise typer.Exit(1) from exc

    if not results:
        console.print("[yellow]No videos were processed.[/]")
        raise typer.Exit(0)

    # --- Write reports ---
    report_paths = write_all_reports(results, output)

    # --- Print a rich summary table ---
    table = Table(
        title="Filter Results",
        box=box.ROUNDED,
        show_lines=False,
        highlight=True,
    )
    table.add_column("Video", style="dim", max_width=40, overflow="fold")
    table.add_column("Score", justify="right")
    table.add_column("Status", justify="center")
    table.add_column("Rejection Reason", max_width=35, overflow="fold")

    for r in sorted(results, key=lambda x: x.overall_score, reverse=True):
        status = "[green]ACCEPTED[/]" if r.accepted else "[red]REJECTED[/]"
        reason = r.rejection_reason or ""
        table.add_row(
            r.filename,
            f"{r.overall_score:.3f}",
            status,
            reason,
        )

    console.print(table)

    accepted = sum(1 for r in results if r.accepted)
    total = len(results)
    pct = 100.0 * accepted / total if total else 0

    console.print()
    console.print(
        f"[bold]Summary:[/] Accepted [green]{accepted}[/] / {total} videos ({pct:.1f}%)"
    )
    console.print(f"  Reports saved to [cyan]{output}[/]")
    console.print(f"    JSON : {report_paths['json'].name}")
    console.print(f"    CSV  : {report_paths['csv'].name}")
    console.print(f"    Text : {report_paths['text'].name}")
    console.rule()


if __name__ == "__main__":
    app()
