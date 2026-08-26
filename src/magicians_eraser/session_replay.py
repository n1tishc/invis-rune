"""Deterministic, non-persisting replay of the live camera-session coordinator."""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from magicians_eraser.calibration import CleanPlateCalibration
from magicians_eraser.camera_session import (
    CameraCommand,
    CameraSession,
    CameraSessionConfig,
    CameraSessionResult,
    DisplayDiagnostics,
    IdentityFrameProcessor,
    ProcessedFrame,
)
from magicians_eraser.camera_session_cli import (
    calibration_presentation_message,
    render_camera_frame,
)
from magicians_eraser.hand_observation import HandObservation
from magicians_eraser.recording import DevelopmentFixtureSource
from magicians_eraser.target_acquisition import TargetAcquirer, TargetMaskAcquisition
from magicians_eraser.target_tracking import TargetTracker, TargetTrackingCoordinator
from magicians_eraser.temporal import (
    FramePacket,
    MaskCandidate,
    MaskResult,
    TargetId,
    TargetPrompt,
)


@dataclass(frozen=True)
class ReplayTemporalResult:
    """One scripted temporal result, identified by its recorded source frame."""

    frame_id: int
    mask: NDArray[np.bool_]
    backend_score: float | None = 1.0
    inference_ms: float = 1.0
    target_id: TargetId | None = None
    captured_at_ns: int | None = None


@dataclass(frozen=True)
class ReplayScript:
    """The deterministic interaction and temporal inputs for one replay."""

    commands_by_presented_frame: Mapping[int, tuple[CameraCommand, ...]] = field(
        default_factory=dict
    )
    hand_observations_by_frame: Mapping[int, HandObservation] = field(default_factory=dict)
    proposals_by_frame: Mapping[int, tuple[MaskCandidate, ...]] = field(default_factory=dict)
    temporal_results_by_frame: Mapping[int, ReplayTemporalResult] = field(default_factory=dict)
    clock_step_ns: int = 1_000_000

    def __post_init__(self) -> None:
        if self.clock_step_ns <= 0:
            raise ValueError("replay clock step must be positive")
        if any(frame_count < 0 for frame_count in self.commands_by_presented_frame):
            raise ValueError("replay command positions must not be negative")


@dataclass(frozen=True)
class ReplayCleanup:
    source_closed: bool
    display_closed: bool
    hand_observer_closed: bool
    temporal_segmenter_closed: bool | None


@dataclass(frozen=True)
class CompleteCameraReplay:
    """Public observations from one replayed live-camera session."""

    fixture_directory: Path
    result: CameraSessionResult
    rendered_frames: tuple[NDArray[np.uint8], ...]
    diagnostics: tuple[DisplayDiagnostics, ...]
    presentation_messages: tuple[str, ...]
    debug_frames: tuple[NDArray[np.uint8], ...]
    cleanup: ReplayCleanup


class ReplayClock:
    """A monotonic clock advanced by recorded capture time and deterministic ticks."""

    def __init__(self, start_at_ns: int, *, step_ns: int) -> None:
        self._now_ns = start_at_ns
        self._step_ns = step_ns

    def observe_capture(self, frame: FramePacket) -> None:
        self._now_ns = max(self._now_ns, frame.captured_at_ns)

    def __call__(self) -> int:
        self._now_ns += self._step_ns
        return self._now_ns


class ReplayCameraSource:
    """One-frame-at-a-time source that prevents asynchronous replay from outrunning display."""

    def __init__(
        self,
        fixture: DevelopmentFixtureSource,
        *,
        displayed_frame_count: Callable[[], int],
        clock: ReplayClock,
    ) -> None:
        self._frames = fixture.frames
        self._displayed_frame_count = displayed_frame_count
        self._clock = clock
        self._next_frame = 0
        self._closed = False
        height, width = self._frames[0].bgr.shape[:2]
        self.capture_resolution = (width, height)
        self.canonical_resolution = (width, height)
        self.dropped_capture_frames = 0

    @property
    def closed(self) -> bool:
        return self._closed

    def read(self, timeout_seconds: float | None = None) -> FramePacket | None:
        del timeout_seconds
        if self._next_frame >= len(self._frames):
            return None
        if self._displayed_frame_count() < self._next_frame:
            return None
        frame = self._frames[self._next_frame]
        self._next_frame += 1
        self._clock.observe_capture(frame)
        return frame

    def close(self) -> None:
        self._closed = True


class ReplayCameraDisplay:
    """Records real Presentation/Debug rendering while supplying scripted key input."""

    def __init__(
        self,
        commands_by_presented_frame: Mapping[int, tuple[CameraCommand, ...]],
        *,
        quit_after_frames: int,
    ) -> None:
        self._commands = {
            frame_count: deque(commands)
            for frame_count, commands in commands_by_presented_frame.items()
        }
        self._quit_after_frames = quit_after_frames
        self.diagnostics: list[DisplayDiagnostics] = []
        self.rendered_frames: list[NDArray[np.uint8]] = []
        self.debug_frames: list[NDArray[np.uint8]] = []
        self.presentation_messages: list[str] = []
        self.closed = False

    def show(
        self,
        frame: ProcessedFrame,
        diagnostics: DisplayDiagnostics,
        *,
        debug: bool,
    ) -> None:
        self.diagnostics.append(diagnostics)
        rendered = render_camera_frame(frame, diagnostics, debug=debug)
        self.rendered_frames.append(rendered)
        if debug:
            self.debug_frames.append(rendered)
        message = _presentation_message(diagnostics)
        if message is not None:
            self.presentation_messages.append(message)

    def poll(self) -> CameraCommand:
        displayed = len(self.diagnostics)
        commands = self._commands.get(displayed)
        if commands:
            return commands.popleft()
        if displayed >= self._quit_after_frames:
            return CameraCommand.QUIT
        return CameraCommand.CONTINUE

    def close(self) -> None:
        self.closed = True


class ReplayHandObserver:
    """Delivers frame-bound hand observations without a model or background worker."""

    def __init__(self, observations_by_frame: Mapping[int, HandObservation]) -> None:
        self._observations = dict(observations_by_frame)
        self._latest: HandObservation | None = None
        self.closed = False

    @property
    def latest(self) -> HandObservation | None:
        return self._latest

    @property
    def dropped_frames(self) -> int:
        return 0

    def submit(self, frame: FramePacket) -> None:
        observation = self._observations.get(frame.frame_id)
        if observation is not None and observation.is_for_frame(frame):
            self._latest = observation

    def observation_for(self, frame_id: int) -> HandObservation | None:
        if self._latest is not None and self._latest.source_frame_id == frame_id:
            return self._latest
        return None

    def raise_if_failed(self) -> None:
        pass

    def close(self) -> None:
        self.closed = True


class ScriptedTemporalSegmenter:
    """Frame-addressed temporal results used by the real acquisition and tracking adapters."""

    def __init__(
        self,
        *,
        proposals_by_frame: Mapping[int, tuple[MaskCandidate, ...]],
        results_by_frame: Mapping[int, ReplayTemporalResult],
    ) -> None:
        self._proposals = dict(proposals_by_frame)
        self._results = dict(results_by_frame)
        self._target_id: TargetId | None = None
        self.closed = False

    def propose(self, frame: FramePacket, prompt: TargetPrompt) -> list[MaskCandidate]:
        del prompt
        return list(self._proposals.get(frame.frame_id, ()))

    def initialize(
        self,
        frame: FramePacket,
        target_id: TargetId,
        initial_mask: NDArray[np.bool_],
    ) -> MaskResult:
        del initial_mask
        self._target_id = target_id
        return self._result_for(frame, target_id)

    def track(self, frame: FramePacket) -> MaskResult:
        if self._target_id is None:
            raise RuntimeError("replay tracking requires initialization")
        return self._result_for(frame, self._target_id)

    def reset(self) -> None:
        self._target_id = None

    def close(self) -> None:
        self.closed = True

    def _result_for(self, frame: FramePacket, target_id: TargetId) -> MaskResult:
        scripted = self._results.get(frame.frame_id)
        if scripted is None:
            raise RuntimeError(f"replay has no temporal result for frame {frame.frame_id}")
        return MaskResult(
            target_id=target_id if scripted.target_id is None else scripted.target_id,
            frame_id=frame.frame_id,
            captured_at_ns=(
                frame.captured_at_ns if scripted.captured_at_ns is None else scripted.captured_at_ns
            ),
            mask=scripted.mask,
            backend_score=scripted.backend_score,
            inference_ms=scripted.inference_ms,
        )


def run_complete_camera_replay(
    fixture: DevelopmentFixtureSource,
    script: ReplayScript,
    *,
    configuration: CameraSessionConfig = CameraSessionConfig(),
    calibration: CleanPlateCalibration | None = None,
) -> CompleteCameraReplay:
    """Run a recorded development fixture through the unchanged live coordinator.

    This adapter never creates a recorder or a report: retention stays an explicit
    live-camera choice, even when tests replay private input frames.
    """

    _validate_replay_geometry(fixture, configuration)
    clock = ReplayClock(fixture.frames[0].captured_at_ns, step_ns=script.clock_step_ns)
    display = ReplayCameraDisplay(
        script.commands_by_presented_frame,
        quit_after_frames=len(fixture.frames),
    )
    source = ReplayCameraSource(
        fixture,
        displayed_frame_count=lambda: len(display.diagnostics),
        clock=clock,
    )
    hand_observer = ReplayHandObserver(script.hand_observations_by_frame)
    temporal_segmenter: ScriptedTemporalSegmenter | None = None
    acquisition: TargetAcquirer | None = None
    tracking: TargetTrackingCoordinator | None = None
    if script.proposals_by_frame or script.temporal_results_by_frame:
        temporal_segmenter = ScriptedTemporalSegmenter(
            proposals_by_frame=script.proposals_by_frame,
            results_by_frame=script.temporal_results_by_frame,
        )
        acquisition = TargetMaskAcquisition(temporal_segmenter, configuration.target_acquisition)
        tracking = TargetTracker(
            temporal_segmenter,
            configuration.target_tracking,
            close_segmenter=False,
        )
    result = CameraSession(
        configuration=configuration,
        source=source,
        processor=IdentityFrameProcessor(),
        display=display,
        clock=clock,
        calibration=calibration,
        hand_observer=hand_observer,
        target_acquisition=acquisition,
        target_tracking=tracking,
    ).run()
    return CompleteCameraReplay(
        fixture_directory=fixture.fixture_directory,
        result=result,
        rendered_frames=tuple(display.rendered_frames),
        diagnostics=tuple(display.diagnostics),
        presentation_messages=tuple(display.presentation_messages),
        debug_frames=tuple(display.debug_frames),
        cleanup=ReplayCleanup(
            source_closed=source.closed,
            display_closed=display.closed,
            hand_observer_closed=hand_observer.closed,
            temporal_segmenter_closed=(
                None if temporal_segmenter is None else temporal_segmenter.closed
            ),
        ),
    )


def _validate_replay_geometry(
    fixture: DevelopmentFixtureSource,
    configuration: CameraSessionConfig,
) -> None:
    height, width = fixture.frames[0].bgr.shape[:2]
    if (width, height) != (configuration.width, configuration.height):
        raise ValueError(
            "replay fixture geometry does not match the camera session's canonical resolution"
        )


def _presentation_message(diagnostics: DisplayDiagnostics) -> str | None:
    return (
        diagnostics.vanish.presentation_message
        or diagnostics.target_tracking.presentation_message
        or diagnostics.target_acquisition.presentation_message
        or diagnostics.lasso.presentation_message
        or calibration_presentation_message(diagnostics)
    )
