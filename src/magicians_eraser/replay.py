from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from PIL import Image

from magicians_eraser.recording import RecordedFrameSource
from magicians_eraser.temporal import MaskResult, TemporalSegmenter

OVERLAY_RGB = np.array([0, 220, 255], dtype=np.float32)
OVERLAY_OPACITY = 0.45


@dataclass(frozen=True)
class ReplayReport:
    fixture_id: str
    target_id: str
    results: tuple[MaskResult, ...]


def run_recorded_demo(
    source: RecordedFrameSource,
    segmenter: TemporalSegmenter,
    output_directory: Path,
) -> ReplayReport:
    output = output_directory.resolve()
    if output.is_relative_to(source.fixture_directory):
        raise ValueError("overlay output must be outside the source recording")
    output.mkdir(parents=True, exist_ok=False)

    results: list[MaskResult] = []
    try:
        for index, frame in enumerate(source.frames):
            if index == 0:
                result = segmenter.initialize(frame, source.target_id, source.initial_mask)
            else:
                result = segmenter.track(frame)
            results.append(result)
            _write_overlay(frame.bgr, result, output / f"{frame.frame_id:010d}.png")
    finally:
        segmenter.close()

    report = ReplayReport(source.fixture_id, source.target_id, tuple(results))
    (output / "results.json").write_text(
        json.dumps(_report_document(report), indent=2) + "\n",
        encoding="utf-8",
    )
    return report


def _write_overlay(bgr: NDArray[np.uint8], result: MaskResult, path: Path) -> None:
    rgb = np.ascontiguousarray(bgr[:, :, ::-1]).copy()
    blended = np.round(
        rgb[result.mask].astype(np.float32) * (1.0 - OVERLAY_OPACITY)
        + OVERLAY_RGB * OVERLAY_OPACITY
    ).astype(np.uint8)
    rgb[result.mask] = blended
    Image.fromarray(rgb, mode="RGB").save(path)


def _report_document(report: ReplayReport) -> dict[str, object]:
    return {
        "schema_version": 1,
        "fixture_id": report.fixture_id,
        "target_id": report.target_id,
        "frames": [
            {
                "target_id": result.target_id,
                "frame_id": result.frame_id,
                "captured_at_ns": result.captured_at_ns,
                "backend_score": result.backend_score,
                "inference_ms": result.inference_ms,
                "mask_pixels": int(np.count_nonzero(result.mask)),
            }
            for result in report.results
        ],
    }
