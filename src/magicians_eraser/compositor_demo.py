from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np
from numpy.typing import NDArray
from PIL import Image

from magicians_eraser.compositor import (
    CANONICAL_HEIGHT,
    CANONICAL_WIDTH,
    CleanPlateCompositor,
    CompositorConfig,
    CompositorContractError,
)
from magicians_eraser.temporal import FramePacket, owned_binary_mask

REQUIRED_DEMO_MOTIONS = frozenset(("stationary", "translation", "rotation", "scale"))
ALLOWED_DEMO_MOTIONS = REQUIRED_DEMO_MOTIONS


class CompositeFixtureError(ValueError):
    """A compositor fixture is missing, unsafe, or internally inconsistent."""


@dataclass(frozen=True)
class CompositeFixtureFrame:
    packet: FramePacket
    target_mask: NDArray[np.bool_]
    motion: str


@dataclass(frozen=True)
class CompositeFixtureSource:
    fixture_id: str
    fixture_directory: Path
    clean_plate_bgr: NDArray[np.uint8]
    frames: tuple[CompositeFixtureFrame, ...]

    @classmethod
    def open(cls, directory: Path) -> CompositeFixtureSource:
        fixture_root = directory.resolve()
        manifest_path = fixture_root / "compositing.json"
        try:
            document: Any = json.loads(manifest_path.read_text(encoding="utf-8"))
            if document["schema_version"] != 1:
                raise CompositeFixtureError("compositing schema_version must be 1")
            fixture_id = str(document["fixture_id"])
            clean_plate_path = _fixture_path(fixture_root, str(document["clean_plate"]))
            entries = document["frames"]
        except FileNotFoundError as error:
            raise CompositeFixtureError(
                f"compositing manifest not found: {manifest_path}"
            ) from error
        except (KeyError, TypeError, json.JSONDecodeError) as error:
            raise CompositeFixtureError(f"invalid compositing manifest: {manifest_path}") from error

        if not fixture_id:
            raise CompositeFixtureError("fixture_id must not be empty")
        if not entries:
            raise CompositeFixtureError("compositing fixture must contain at least one frame")

        try:
            clean_plate = _read_bgr(clean_plate_path)
            frames: list[CompositeFixtureFrame] = []
            previous_frame_id = -1
            previous_timestamp = -1
            for entry in entries:
                frame_path = _fixture_path(fixture_root, str(entry["file"]))
                mask_path = _fixture_path(fixture_root, str(entry["mask"]))
                packet = FramePacket(
                    frame_id=int(entry["frame_id"]),
                    captured_at_ns=int(entry["captured_at_ns"]),
                    bgr=_read_bgr(frame_path),
                )
                raw_mask = np.asarray(Image.open(mask_path).convert("L"), dtype=np.uint8) > 0
                mask = owned_binary_mask(raw_mask, (CANONICAL_HEIGHT, CANONICAL_WIDTH))
                motion = str(entry["motion"])
                if motion not in ALLOWED_DEMO_MOTIONS:
                    raise CompositeFixtureError(f"unsupported frame motion label: {motion!r}")
                if not mask.any():
                    raise CompositeFixtureError("every supplied Target mask must contain pixels")
                if packet.frame_id <= previous_frame_id:
                    raise CompositeFixtureError("fixture frame identities must increase")
                if packet.captured_at_ns <= previous_timestamp:
                    raise CompositeFixtureError("fixture capture timestamps must increase")
                previous_frame_id = packet.frame_id
                previous_timestamp = packet.captured_at_ns
                frames.append(CompositeFixtureFrame(packet, mask, motion))
        except (OSError, TypeError, ValueError, CompositorContractError) as error:
            raise CompositeFixtureError(f"invalid compositing fixture contents: {error}") from error

        owned_plate = np.ascontiguousarray(clean_plate).copy()
        owned_plate.flags.writeable = False
        return cls(fixture_id, fixture_root, owned_plate, tuple(frames))


@dataclass(frozen=True)
class CompositeTimingSummary:
    p50: float
    p95: float
    maximum: float


@dataclass(frozen=True)
class CompositeBenchmarkConfig:
    session_id: str
    iterations: int = 120
    minimum_duration_seconds: float = 30.0
    minimum_fps: float = 30.0
    maximum_memory_growth_bytes: int = 64 * 1024 * 1024
    maximum_steady_memory_growth_bytes: int = 8 * 1024 * 1024

    def __post_init__(self) -> None:
        if not self.session_id:
            raise ValueError("benchmark session_id must not be empty")
        if self.iterations < 1:
            raise ValueError("benchmark iterations must be positive")
        if self.minimum_duration_seconds < 0:
            raise ValueError("minimum benchmark duration must not be negative")
        if self.minimum_fps <= 0:
            raise ValueError("minimum FPS must be positive")
        if self.maximum_memory_growth_bytes < 0:
            raise ValueError("maximum memory growth must not be negative")
        if self.maximum_steady_memory_growth_bytes < 0:
            raise ValueError("maximum steady memory growth must not be negative")


@dataclass(frozen=True)
class CompositeBenchmarkReport:
    fixture_id: str
    session_id: str
    status: str
    input_resolution: tuple[int, int]
    frame_count: int
    duration_seconds: float
    composite_ms: CompositeTimingSummary
    effective_fps: float
    peak_process_memory_bytes: int
    process_memory_growth_bytes: int
    steady_state_memory_growth_bytes: int
    motions: tuple[str, ...]
    compositor: CompositorConfig
    benchmark: CompositeBenchmarkConfig
    blockers: tuple[str, ...]


class MonotonicClock(Protocol):
    def __call__(self) -> int: ...


class ProcessMemory(Protocol):
    def current_process_bytes(self) -> int: ...


def run_compositor_demo(
    source: CompositeFixtureSource,
    compositor: CleanPlateCompositor,
    configuration: CompositeBenchmarkConfig,
    memory: ProcessMemory,
    *,
    development_output: Path | None = None,
    clock: MonotonicClock = time.perf_counter_ns,
) -> CompositeBenchmarkReport:
    """Render and benchmark a supplied-mask fixture without retaining output by default."""

    output = _prepare_development_output(source, development_output)
    timings_ms: list[float] = []
    memory_samples = [memory.current_process_bytes()]
    motions = tuple(dict.fromkeys(frame.motion for frame in source.frames))
    started_at_ns = clock()

    try:
        index = 0
        while (
            index < configuration.iterations
            or (clock() - started_at_ns) / 1e9 < configuration.minimum_duration_seconds
        ):
            fixture_frame = source.frames[index % len(source.frames)]
            frame_started_at_ns = clock()
            rendered = compositor.render(fixture_frame.packet.bgr, fixture_frame.target_mask)
            timings_ms.append((clock() - frame_started_at_ns) / 1_000_000)
            memory_samples.append(memory.current_process_bytes())
            if output is not None and index < len(source.frames):
                _write_bgr(rendered, output / f"{fixture_frame.packet.frame_id:010d}.png")
            index += 1
    finally:
        compositor.reset()

    duration_seconds = (clock() - started_at_ns) / 1e9
    effective_fps = 0.0 if duration_seconds <= 0 else len(timings_ms) / duration_seconds
    memory_growth = memory_samples[-1] - memory_samples[0]
    steady_memory_growth = memory_samples[-1] - memory_samples[len(memory_samples) // 2]
    blockers = _benchmark_blockers(
        configuration,
        source.frames,
        effective_fps,
        memory_growth,
        steady_memory_growth,
    )
    return CompositeBenchmarkReport(
        fixture_id=source.fixture_id,
        session_id=configuration.session_id,
        status="qualified" if not blockers else "blocked",
        input_resolution=(CANONICAL_WIDTH, CANONICAL_HEIGHT),
        frame_count=len(timings_ms),
        duration_seconds=duration_seconds,
        composite_ms=_timing(timings_ms),
        effective_fps=effective_fps,
        peak_process_memory_bytes=max(memory_samples),
        process_memory_growth_bytes=memory_growth,
        steady_state_memory_growth_bytes=steady_memory_growth,
        motions=motions,
        compositor=compositor.configuration,
        benchmark=configuration,
        blockers=blockers,
    )


def write_compositor_report(report: CompositeBenchmarkReport, path: Path) -> None:
    output = path.resolve()
    if output.exists():
        raise FileExistsError(f"compositor report already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    document = asdict(report)
    document["schema_version"] = 1
    temporary = output.with_name(f".{output.name}.part")
    try:
        temporary.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")
        temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)


def _fixture_path(root: Path, relative_name: str) -> Path:
    candidate = (root / relative_name).resolve()
    if not candidate.is_relative_to(root):
        raise CompositeFixtureError(f"compositing path leaves fixture directory: {relative_name}")
    return candidate


def _read_bgr(path: Path) -> NDArray[np.uint8]:
    rgb = np.asarray(Image.open(path).convert("RGB"), dtype=np.uint8)
    if rgb.shape != (CANONICAL_HEIGHT, CANONICAL_WIDTH, 3):
        raise CompositeFixtureError(
            f"{path.name} must be {CANONICAL_WIDTH}x{CANONICAL_HEIGHT}; "
            f"received {rgb.shape[1]}x{rgb.shape[0]}"
        )
    return np.ascontiguousarray(rgb[:, :, ::-1])


def _prepare_development_output(
    source: CompositeFixtureSource,
    requested: Path | None,
) -> Path | None:
    if requested is None:
        return None
    output = requested.resolve()
    if output.is_relative_to(source.fixture_directory):
        raise ValueError("development output must be outside the source fixture")
    output.mkdir(parents=True, exist_ok=False)
    return output


def _write_bgr(frame: NDArray[np.uint8], path: Path) -> None:
    Image.fromarray(np.ascontiguousarray(frame[:, :, ::-1]), mode="RGB").save(path)


def _timing(values: list[float]) -> CompositeTimingSummary:
    samples = np.asarray(values, dtype=np.float64)
    return CompositeTimingSummary(
        p50=float(np.percentile(samples, 50)),
        p95=float(np.percentile(samples, 95)),
        maximum=float(np.max(samples)),
    )


def _benchmark_blockers(
    configuration: CompositeBenchmarkConfig,
    frames: tuple[CompositeFixtureFrame, ...],
    effective_fps: float,
    memory_growth: int,
    steady_memory_growth: int,
) -> tuple[str, ...]:
    blockers: list[str] = []
    motions = tuple(frame.motion for frame in frames)
    missing_motions = REQUIRED_DEMO_MOTIONS.difference(motions)
    if missing_motions:
        blockers.append(f"fixture is missing motion evidence: {', '.join(sorted(missing_motions))}")
    blockers.extend(_motion_evidence_blockers(frames))
    if effective_fps < configuration.minimum_fps:
        blockers.append(
            f"composited {effective_fps:.1f} FPS; required {configuration.minimum_fps:.1f} FPS"
        )
    if memory_growth > configuration.maximum_memory_growth_bytes:
        blockers.append(
            f"process memory grew {memory_growth} bytes; maximum "
            f"{configuration.maximum_memory_growth_bytes} bytes"
        )
    if steady_memory_growth > configuration.maximum_steady_memory_growth_bytes:
        blockers.append(
            f"steady-state process memory grew {steady_memory_growth} bytes; maximum "
            f"{configuration.maximum_steady_memory_growth_bytes} bytes"
        )
    return tuple(blockers)


def _motion_evidence_blockers(
    frames: tuple[CompositeFixtureFrame, ...],
) -> tuple[str, ...]:
    by_motion = {frame.motion: frame.target_mask for frame in frames}
    stationary = by_motion.get("stationary")
    if stationary is None:
        return ()

    base_area, base_center, base_bounds = _mask_geometry(stationary)
    blockers: list[str] = []
    translation = by_motion.get("translation")
    if translation is not None:
        area, center, _ = _mask_geometry(translation)
        displacement = float(np.hypot(center[0] - base_center[0], center[1] - base_center[1]))
        if displacement < 25.0 or not 0.8 <= area / base_area <= 1.2:
            blockers.append("translation mask lacks centroid motion at approximately fixed area")

    rotation = by_motion.get("rotation")
    if rotation is not None:
        area, _, bounds = _mask_geometry(rotation)
        base_box_area = base_bounds[0] * base_bounds[1]
        box_area = bounds[0] * bounds[1]
        if not 0.8 <= area / base_area <= 1.2 or box_area / base_box_area < 1.2:
            blockers.append("rotation mask lacks the expected changed orientation bounds")

    scale = by_motion.get("scale")
    if scale is not None:
        area, _, _ = _mask_geometry(scale)
        if area / base_area < 1.3:
            blockers.append("scale mask lacks a material area increase")
    return tuple(blockers)


def _mask_geometry(
    mask: NDArray[np.bool_],
) -> tuple[int, tuple[float, float], tuple[int, int]]:
    y_coordinates, x_coordinates = np.nonzero(mask)
    area = int(x_coordinates.size)
    center = (float(np.mean(x_coordinates)), float(np.mean(y_coordinates)))
    bounds = (
        int(np.max(x_coordinates) - np.min(x_coordinates) + 1),
        int(np.max(y_coordinates) - np.min(y_coordinates) + 1),
    )
    return area, center, bounds
