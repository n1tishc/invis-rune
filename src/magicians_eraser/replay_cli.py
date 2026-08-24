from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from magicians_eraser.assets import (
    DEFAULT_MANIFEST,
    DEFAULT_MODEL_DIRECTORY,
    load_backend,
    preflight_backend,
)
from magicians_eraser.recording import RecordedFrameSource
from magicians_eraser.replay import run_recorded_demo
from magicians_eraser.runtime import verify_runtime
from magicians_eraser.trackers.edgetam import EdgeTAMRecordedSegmenter


def replay_main(arguments: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Propagate a supplied Target mask and write explicit overlay frames."
    )
    parser.add_argument("--recording", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--backend", choices=("edgetam",), default="edgetam")
    parser.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"), default="auto")
    options = parser.parse_args(arguments)

    try:
        runtime_summary = verify_runtime()
        backend = load_backend(DEFAULT_MANIFEST, options.backend)
        if preflight_backend(
            backend,
            DEFAULT_MODEL_DIRECTORY,
            manifest_path=DEFAULT_MANIFEST,
        ):
            return 2
        source = RecordedFrameSource.open(options.recording)
        segmenter = EdgeTAMRecordedSegmenter.load(source, device=options.device)
        report = run_recorded_demo(source, segmenter, options.output)
    except (OSError, RuntimeError, ValueError) as error:
        print(f"Recorded tracker demo failed: {error}", file=sys.stderr)
        return 2

    total_inference_ms = sum(result.inference_ms for result in report.results)
    print(f"Runtime: {runtime_summary}")
    print(f"Backend: {backend.name} @ {backend.revision}")
    print(f"Fixture: {report.fixture_id}; Target: {report.target_id}")
    print(f"Overlay frames: {len(report.results)}; total inference: {total_inference_ms:.1f} ms")
    print(f"Results: {options.output.resolve() / 'results.json'}")
    return 0
