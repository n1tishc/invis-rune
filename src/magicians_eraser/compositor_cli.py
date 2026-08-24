from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from magicians_eraser.compositor import CleanPlateCompositor, CompositorConfig
from magicians_eraser.compositor_demo import (
    CompositeBenchmarkConfig,
    CompositeFixtureSource,
    run_compositor_demo,
    write_compositor_report,
)
from magicians_eraser.live_io import PeakProcessMemory
from magicians_eraser.runtime import verify_compositor_runtime


def compositor_main(arguments: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Prove fixed-camera Clean Plate compositing with supplied 720p masks."
    )
    parser.add_argument("--fixture", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--session-id", required=True)
    parser.add_argument(
        "--development-output",
        type=Path,
        help="explicitly retain one rendered PNG for each source frame",
    )
    parser.add_argument("--iterations", type=int, default=120)
    parser.add_argument("--duration-seconds", type=float, default=30.0)
    parser.add_argument("--mask-expansion-px", type=int, default=3)
    parser.add_argument("--edge-feather-px", type=int, default=3)
    options = parser.parse_args(arguments)

    try:
        if options.report.exists():
            raise FileExistsError(f"compositor report already exists: {options.report}")
        runtime_summary = verify_compositor_runtime()
        source = CompositeFixtureSource.open(options.fixture)
        compositor = CleanPlateCompositor(
            source.clean_plate_bgr,
            CompositorConfig(
                mask_expansion_px=options.mask_expansion_px,
                edge_feather_px=options.edge_feather_px,
            ),
        )
        report = run_compositor_demo(
            source,
            compositor,
            CompositeBenchmarkConfig(
                session_id=options.session_id,
                iterations=options.iterations,
                minimum_duration_seconds=options.duration_seconds,
            ),
            PeakProcessMemory(),
            development_output=options.development_output,
        )
        write_compositor_report(report, options.report)
    except (OSError, RuntimeError, ValueError) as error:
        print(f"Clean Plate compositor proof failed: {error}", file=sys.stderr)
        return 2

    print(f"Runtime: {runtime_summary}")
    print(f"Fixture: {report.fixture_id}; session: {report.session_id}")
    print(f"Compositor status: {report.status}")
    print(f"Effective FPS: {report.effective_fps:.1f}")
    print(f"p95 composite latency: {report.composite_ms.p95:.2f} ms")
    print(f"Peak process memory: {report.peak_process_memory_bytes} bytes")
    print(f"Report: {options.report.resolve()}")
    if options.development_output is not None:
        print(f"Rendered development frames: {options.development_output.resolve()}")
    for blocker in report.blockers:
        print(f"BLOCKED: {blocker}")
    return 0 if report.status == "qualified" else 1
