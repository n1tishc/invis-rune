from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

from magicians_eraser.temporal import FramePacket, MaskResult, TargetId, owned_binary_mask

REQUIRED_MOTIONS = frozenset(("translation", "rotation", "scale", "occlusion"))
OCCLUSION_GRACE_NS = 500_000_000


@dataclass(frozen=True)
class TimingSummary:
    p50: float
    p95: float
    maximum: float


@dataclass(frozen=True)
class QualificationEnvironment:
    model_sha256: str
    backend_revision: str
    python_version: str
    dependency_versions: Mapping[str, str]
    model_revision: str | None = None


@dataclass(frozen=True)
class LiveQualificationConfig:
    session_id: str
    target_id: TargetId
    backend: str
    compute_backend: str
    inference_resolution: int
    run_duration_seconds: float
    required_duration_seconds: float
    warmup_frames: int
    minimum_displayed_fps: float
    maximum_p95_end_to_end_ms: float
    maximum_memory_growth_bytes: int
    temporal_memory_limit_frames: int
    exercised_motions: tuple[str, ...]
    identity_preserved: bool

    def __post_init__(self) -> None:
        if not self.session_id or not self.target_id or not self.backend:
            raise ValueError("qualification identities and backend must not be empty")
        if self.compute_backend != "mps":
            raise ValueError("live M2 qualification requires the PyTorch MPS compute backend")
        if self.inference_resolution not in {256, 512, 768, 1024}:
            raise ValueError("tested EdgeTAM inference resolutions are 1024, 768, 512, and 256")
        if self.run_duration_seconds < 0 or self.required_duration_seconds < 0:
            raise ValueError("run and required durations must not be negative")
        if self.warmup_frames < 0:
            raise ValueError("warmup frame count must not be negative")


@dataclass(frozen=True)
class QualificationReport:
    session_id: str
    target_id: TargetId
    backend: str
    compute_backend: str
    capture_resolution: tuple[int, int]
    display_resolution: tuple[int, int]
    inference_resolution: tuple[int, int]
    status: str
    frame_count: int
    duration_seconds: float
    warm_start_ms: float
    steady_state_inference_ms: TimingSummary
    end_to_end_ms: TimingSummary
    displayed_fps: float
    peak_process_memory_bytes: int
    process_memory_growth_bytes: int
    peak_temporal_memory_frames: int
    validation_failures: tuple[str, ...]
    tracking_loss_count: int
    exercised_motions: tuple[str, ...]
    identity_preserved: bool
    blockers: tuple[str, ...]
    environment: QualificationEnvironment
    dropped_capture_frames: int
    dropped_inference_frames: int
    acquisition_retries: int | None
    severe_unrelated_region_erasure: bool | None


class LiveFrameSource(Protocol):
    @property
    def capture_resolution(self) -> tuple[int, int]: ...

    @property
    def canonical_resolution(self) -> tuple[int, int]: ...

    def read(self) -> FramePacket | None: ...

    def close(self) -> None: ...


class LiveTracker(Protocol):
    def initialize(
        self,
        frame: FramePacket,
        target_id: TargetId,
        initial_mask: NDArray[np.bool_],
    ) -> MaskResult: ...

    def track(self, frame: FramePacket) -> MaskResult: ...

    def temporal_memory_frames(self) -> int: ...

    def close(self) -> None: ...


class LiveDisplay(Protocol):
    def present(self, frame: FramePacket, mask: NDArray[np.bool_] | None) -> tuple[bool, int]: ...

    def close(self) -> None: ...


class ProcessMemory(Protocol):
    def current_process_bytes(self) -> int: ...


class LiveQualificationSession:
    """Runs one explicitly observed Target trial and returns numerical evidence only."""

    def __init__(
        self,
        *,
        source: LiveFrameSource,
        tracker: LiveTracker,
        display: LiveDisplay,
        memory: ProcessMemory,
        environment: QualificationEnvironment,
    ) -> None:
        self._source = source
        self._tracker = tracker
        self._display = display
        self._memory = memory
        self._environment = environment

    def run(
        self,
        configuration: LiveQualificationConfig,
        initial_mask: NDArray[np.bool_],
        *,
        initial_frame: FramePacket | None = None,
    ) -> QualificationReport:
        results: list[MaskResult] = []
        displayed_at_ns: list[int] = []
        end_to_end_ms: list[float] = []
        memory_samples: list[int] = []
        temporal_memory_samples: list[int] = []
        validation_failures: list[str] = []
        occluded_since_ns: int | None = None
        tracking_loss_count = 0

        try:
            first_frame = initial_frame if initial_frame is not None else self._source.read()
            if first_frame is None:
                raise RuntimeError("webcam returned no frames")
            supplied_mask = owned_binary_mask(
                initial_mask,
                (first_frame.bgr.shape[0], first_frame.bgr.shape[1]),
            )
            if not supplied_mask.any():
                raise ValueError("supplied Target mask must contain foreground pixels")

            frame: FramePacket | None = first_frame
            while frame is not None:
                result = (
                    self._tracker.initialize(frame, configuration.target_id, supplied_mask)
                    if not results
                    else self._tracker.track(frame)
                )
                _validate_result(result, frame, configuration.target_id)
                results.append(result)
                memory_samples.append(self._memory.current_process_bytes())
                temporal_memory_samples.append(self._tracker.temporal_memory_frames())

                overlay_mask: NDArray[np.bool_] | None = result.mask
                if result.mask.any():
                    occluded_since_ns = None
                else:
                    _append_once(validation_failures, "empty Target mask")
                    overlay_mask = None
                    if occluded_since_ns is None:
                        occluded_since_ns = frame.captured_at_ns
                    elif frame.captured_at_ns - occluded_since_ns > OCCLUSION_GRACE_NS:
                        tracking_loss_count = 1

                keep_running, presentation_ns = self._display.present(frame, overlay_mask)
                displayed_at_ns.append(presentation_ns)
                end_to_end_ms.append((presentation_ns - frame.captured_at_ns) / 1_000_000)
                elapsed_seconds = (frame.captured_at_ns - first_frame.captured_at_ns) / 1e9
                if (
                    not keep_running
                    or tracking_loss_count
                    or elapsed_seconds >= configuration.run_duration_seconds
                ):
                    break
                frame = self._source.read()
        finally:
            self._tracker.close()
            self._source.close()
            self._display.close()

        if not results:
            raise RuntimeError("qualification produced no tracker results")

        duration_seconds = (results[-1].captured_at_ns - results[0].captured_at_ns) / 1e9
        measurement_start = min(configuration.warmup_frames, len(results) - 1)
        steady_start = max(1, measurement_start)
        steady = [result.inference_ms for result in results[steady_start:]]
        if not steady:
            steady = [results[0].inference_ms]
        measured_display_times = displayed_at_ns[measurement_start:]
        if len(measured_display_times) < 2:
            measured_display_times = displayed_at_ns
        measured_end_to_end = end_to_end_ms[measurement_start:] or end_to_end_ms
        measured_memory = memory_samples[measurement_start:] or memory_samples
        displayed_fps = _displayed_fps(measured_display_times)
        memory_growth = measured_memory[-1] - measured_memory[0]
        peak_temporal_frames = max(temporal_memory_samples)
        blockers = _blockers(
            configuration,
            duration_seconds=duration_seconds,
            displayed_fps=displayed_fps,
            end_to_end=_timing(measured_end_to_end),
            memory_growth=memory_growth,
            peak_temporal_frames=peak_temporal_frames,
            tracking_loss_count=tracking_loss_count,
        )
        return QualificationReport(
            session_id=configuration.session_id,
            target_id=configuration.target_id,
            backend=configuration.backend,
            compute_backend=configuration.compute_backend,
            capture_resolution=self._source.capture_resolution,
            display_resolution=self._source.canonical_resolution,
            inference_resolution=(
                configuration.inference_resolution,
                configuration.inference_resolution,
            ),
            status="qualified" if not blockers else "blocked",
            frame_count=len(results),
            duration_seconds=duration_seconds,
            warm_start_ms=results[0].inference_ms,
            steady_state_inference_ms=_timing(steady),
            end_to_end_ms=_timing(measured_end_to_end),
            displayed_fps=displayed_fps,
            peak_process_memory_bytes=max(memory_samples),
            process_memory_growth_bytes=memory_growth,
            peak_temporal_memory_frames=peak_temporal_frames,
            validation_failures=tuple(validation_failures),
            tracking_loss_count=tracking_loss_count,
            exercised_motions=configuration.exercised_motions,
            identity_preserved=configuration.identity_preserved,
            blockers=blockers,
            environment=self._environment,
            dropped_capture_frames=int(getattr(self._source, "dropped_capture_frames", 0)),
            dropped_inference_frames=0,
            acquisition_retries=None,
            severe_unrelated_region_erasure=None,
        )


def write_qualification_report(report: QualificationReport, path: Path) -> None:
    output = path.resolve()
    if output.exists():
        raise FileExistsError(f"qualification report already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    document = asdict(report)
    document["schema_version"] = 1
    temporary = output.with_name(f".{output.name}.part")
    try:
        temporary.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")
        temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)


def _validate_result(result: MaskResult, frame: FramePacket, target_id: TargetId) -> None:
    if result.target_id != target_id:
        raise RuntimeError(
            f"tracker changed Target identity from {target_id!r} to {result.target_id!r}"
        )
    if result.frame_id != frame.frame_id or result.captured_at_ns != frame.captured_at_ns:
        raise RuntimeError("tracker result does not match its live source frame")
    owned_binary_mask(result.mask, (frame.bgr.shape[0], frame.bgr.shape[1]))


def _timing(values: list[float]) -> TimingSummary:
    samples = np.asarray(values, dtype=np.float64)
    return TimingSummary(
        p50=float(np.percentile(samples, 50)),
        p95=float(np.percentile(samples, 95)),
        maximum=float(np.max(samples)),
    )


def _displayed_fps(displayed_at_ns: list[int]) -> float:
    if len(displayed_at_ns) < 2:
        return 0.0
    elapsed_seconds = (displayed_at_ns[-1] - displayed_at_ns[0]) / 1e9
    return 0.0 if elapsed_seconds <= 0 else (len(displayed_at_ns) - 1) / elapsed_seconds


def _blockers(
    configuration: LiveQualificationConfig,
    *,
    duration_seconds: float,
    displayed_fps: float,
    end_to_end: TimingSummary,
    memory_growth: int,
    peak_temporal_frames: int,
    tracking_loss_count: int,
) -> tuple[str, ...]:
    blockers: list[str] = []
    if duration_seconds < configuration.required_duration_seconds:
        blockers.append(
            f"run lasted {duration_seconds:.1f} s; required "
            f"{configuration.required_duration_seconds:.1f} s"
        )
    if displayed_fps < configuration.minimum_displayed_fps:
        blockers.append(
            f"displayed {displayed_fps:.1f} FPS; required "
            f"{configuration.minimum_displayed_fps:.1f} FPS"
        )
    if end_to_end.p95 > configuration.maximum_p95_end_to_end_ms:
        blockers.append(
            f"p95 end-to-end latency was {end_to_end.p95:.1f} ms; maximum "
            f"{configuration.maximum_p95_end_to_end_ms:.1f} ms"
        )
    if memory_growth > configuration.maximum_memory_growth_bytes:
        blockers.append(
            f"process memory grew by {memory_growth} bytes; maximum "
            f"{configuration.maximum_memory_growth_bytes} bytes"
        )
    if peak_temporal_frames > configuration.temporal_memory_limit_frames:
        blockers.append(
            f"temporal state retained {peak_temporal_frames} frames; maximum "
            f"{configuration.temporal_memory_limit_frames}"
        )
    if tracking_loss_count:
        blockers.append("Tracking Loss after 0.5 s occlusion grace")
    missing_motions = REQUIRED_MOTIONS.difference(configuration.exercised_motions)
    if missing_motions:
        blockers.append(f"motions not exercised: {', '.join(sorted(missing_motions))}")
    if not configuration.identity_preserved:
        blockers.append("physical Target identity was not preserved")
    return tuple(blockers)


def _append_once(items: list[str], value: str) -> None:
    if value not in items:
        items.append(value)
