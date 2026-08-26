from __future__ import annotations

import json
import threading
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from enum import Enum
from math import ceil
from pathlib import Path
from typing import Protocol

from magicians_eraser.calibration import (
    CalibrationConfig,
    CalibrationEvent,
    CalibrationView,
    CleanPlate,
    CleanPlateCalibration,
    CleanPlateCaptured,
    SessionState,
)
from magicians_eraser.hand_observation import (
    DEFAULT_HAND_MODEL_PATH,
    HandObservation,
    HandObservationConfig,
    HandObserver,
    NullHandObserver,
)
from magicians_eraser.lasso import (
    LassoCancellationReason,
    LassoCompleted,
    LassoConfig,
    LassoController,
    LassoEvent,
    LassoPhase,
    LassoView,
)
from magicians_eraser.live_io import LatestValueSlot, PeakProcessMemory
from magicians_eraser.recording import _DevelopmentFixtureRecorder
from magicians_eraser.target_acquisition import (
    NullTargetMaskAcquisition,
    TargetAcquirer,
    TargetAcquisitionConfig,
    TargetAcquisitionEvent,
    TargetAcquisitionPhase,
    TargetAcquisitionView,
    TargetMaskAccepted,
    visible_hand_mask,
)
from magicians_eraser.target_tracking import (
    NullTargetTracking,
    TargetTrackingConfig,
    TargetTrackingCoordinator,
    TargetTrackingEvent,
    TargetTrackingPhase,
    TargetTrackingView,
)
from magicians_eraser.temporal import FramePacket, is_result_for_frame
from magicians_eraser.trackers.edgetam import DEFAULT_CHECKPOINT, DEFAULT_CONFIG
from magicians_eraser.vanish import (
    NullVanishCoordinator,
    RevealCompleted,
    TrackingLost,
    VanishConfig,
    VanishCoordinator,
    VanishCoordinatorProtocol,
    VanishEvent,
    VanishView,
)

MAX_PENDING_ACQUISITION_FRAMES = 64


class CameraCommand(Enum):
    CONTINUE = "continue"
    CAPTURE_CLEAN_PLATE = "capture-clean-plate"
    RESET_SESSION = "reset-session"
    CANCEL_LASSO = "cancel-lasso"
    TOGGLE_DEBUG = "toggle-debug"
    QUIT = "quit"


@dataclass(frozen=True)
class PresentationConfig:
    calibration_confirmation_seconds: float = 1.0

    def __post_init__(self) -> None:
        if self.calibration_confirmation_seconds <= 0:
            raise ValueError("calibration confirmation duration must be positive")


@dataclass(frozen=True)
class CameraSessionConfig:
    camera_id: int = 0
    width: int = 1280
    height: int = 720
    handoff_poll_seconds: float = 0.005
    calibration: CalibrationConfig = field(default_factory=CalibrationConfig)
    presentation: PresentationConfig = field(default_factory=PresentationConfig)
    hand_observation: HandObservationConfig = field(default_factory=HandObservationConfig)
    lasso: LassoConfig = field(default_factory=LassoConfig)
    target_acquisition: TargetAcquisitionConfig = field(default_factory=TargetAcquisitionConfig)
    target_tracking: TargetTrackingConfig = field(default_factory=TargetTrackingConfig)
    vanish: VanishConfig = field(default_factory=VanishConfig)
    hand_model_path: Path = DEFAULT_HAND_MODEL_PATH
    tracker_checkpoint_path: Path = DEFAULT_CHECKPOINT
    tracker_config_path: Path = DEFAULT_CONFIG
    tracker_device: str = "mps"
    tracker_inference_resolution: int = 1024
    report_path: Path | None = None
    fixture_recording_directory: Path | None = None

    def __post_init__(self) -> None:
        if self.camera_id < 0:
            raise ValueError("camera identifier must not be negative")
        if (self.width, self.height) != (1280, 720):
            raise ValueError("v1 camera sessions require 1280x720 canonical output")
        if self.handoff_poll_seconds <= 0:
            raise ValueError("handoff polling interval must be positive")
        if self.tracker_device != "mps":
            raise ValueError("v1 live Target acquisition requires the tested MPS device")
        if self.tracker_inference_resolution not in {256, 512, 768, 1024}:
            raise ValueError("unsupported live tracker inference resolution")


@dataclass(frozen=True)
class ProcessedFrame:
    frame: FramePacket
    processing_started_at_ns: int
    processing_finished_at_ns: int

    @property
    def processing_ms(self) -> float:
        return (self.processing_finished_at_ns - self.processing_started_at_ns) / 1_000_000


@dataclass(frozen=True)
class TimingSummary:
    p50: float
    p95: float
    maximum: float


@dataclass(frozen=True)
class StageTimings:
    capture_to_display_ms: TimingSummary
    temporal_inference_ms: TimingSummary
    processing_ms: TimingSummary
    composition_ms: TimingSummary


class ProcessMemory(Protocol):
    def current_process_bytes(self) -> int: ...


@dataclass(frozen=True)
class DisplayDiagnostics:
    configuration: CameraSessionConfig
    fixture_recording_directory: Path | None
    capture_resolution: tuple[int, int]
    canonical_resolution: tuple[int, int]
    dropped_capture_frames: int
    dropped_processing_frames: int
    dropped_display_frames: int
    dropped_tracking_frames: int
    capture_interval_ms: float
    display_interval_ms: float
    processing_ms: float
    end_to_end_ms: float
    stage_timings: StageTimings
    calibration: CalibrationView
    clean_plate: CleanPlate | None
    presented_at_ns: int
    hand_observation: HandObservation | None = None
    hand_debug_observation: HandObservation | None = None
    dropped_hand_frames: int = 0
    lasso: LassoView = field(
        default_factory=lambda: LassoView(
            phase=LassoPhase.IDLE,
            configuration=LassoConfig(),
            controlling_hand=None,
            sampled_points=(),
        )
    )
    target_acquisition: TargetAcquisitionView = field(
        default_factory=lambda: NullTargetMaskAcquisition().view
    )
    target_tracking: TargetTrackingView = field(default_factory=lambda: NullTargetTracking().view)
    vanish: VanishView = field(default_factory=lambda: NullVanishCoordinator().view)


@dataclass(frozen=True)
class CameraSessionResult:
    displayed_frames: int
    dropped_capture_frames: int
    dropped_processing_frames: int
    dropped_display_frames: int
    dropped_tracking_frames: int
    capture_interval_p50_ms: float
    display_interval_p50_ms: float
    processing_p50_ms: float
    end_to_end_p50_ms: float
    end_to_end_p95_ms: float
    stage_timings: StageTimings
    displayed_fps: float
    peak_process_memory_bytes: int
    process_memory_growth_bytes: int
    session_state: SessionState
    target_selection_available: bool
    clean_plate: CleanPlate | None
    hand_observation: HandObservation | None
    dropped_hand_frames: int
    events: tuple[CalibrationEvent, ...]
    lasso_events: tuple[LassoEvent, ...]
    target_acquisition_events: tuple[TargetAcquisitionEvent, ...]
    target_tracking_events: tuple[TargetTrackingEvent, ...]
    vanish_events: tuple[VanishEvent, ...]


class CameraFrameSource(Protocol):
    @property
    def capture_resolution(self) -> tuple[int, int]: ...

    @property
    def canonical_resolution(self) -> tuple[int, int]: ...

    @property
    def dropped_capture_frames(self) -> int: ...

    def read(self, timeout_seconds: float | None = None) -> FramePacket | None: ...

    def close(self) -> None: ...


class FrameProcessor(Protocol):
    def process(self, frame: FramePacket) -> FramePacket: ...

    def request_stop(self) -> None: ...

    def close(self) -> None: ...


class CameraDisplay(Protocol):
    def show(
        self,
        frame: ProcessedFrame,
        diagnostics: DisplayDiagnostics,
        *,
        debug: bool,
    ) -> None: ...

    def poll(self) -> CameraCommand: ...

    def close(self) -> None: ...


class IdentityFrameProcessor:
    """Ticket-04 processing boundary; later slices replace it with the live pipeline."""

    def process(self, frame: FramePacket) -> FramePacket:
        return frame

    def request_stop(self) -> None:
        pass

    def close(self) -> None:
        pass


@dataclass(frozen=True)
class _ProcessingFailure:
    error: BaseException


@dataclass(frozen=True)
class _RuntimeSnapshot:
    configuration: CameraSessionConfig
    capture_resolution: tuple[int, int]
    canonical_resolution: tuple[int, int]
    dropped_capture_frames: int
    dropped_processing_frames: int
    dropped_display_frames: int


class _TimingAccumulator:
    """Keeps fixed-memory, one-millisecond timing percentiles for a live session."""

    _MAXIMUM_BUCKET_MS = 10_000

    def __init__(self) -> None:
        self._buckets = [0] * (self._MAXIMUM_BUCKET_MS + 1)
        self._count = 0
        self._maximum = 0.0

    def observe(self, value_ms: float) -> None:
        bounded = max(0.0, value_ms)
        bucket = min(int(bounded), self._MAXIMUM_BUCKET_MS)
        self._buckets[bucket] += 1
        self._count += 1
        self._maximum = max(self._maximum, bounded)

    @property
    def summary(self) -> TimingSummary:
        return TimingSummary(
            p50=self._percentile(0.50),
            p95=self._percentile(0.95),
            maximum=self._maximum,
        )

    def _percentile(self, fraction: float) -> float:
        if self._count == 0:
            return 0.0
        required = ceil(self._count * fraction)
        seen = 0
        for value_ms, count in enumerate(self._buckets):
            seen += count
            if seen >= required:
                return float(value_ms)
        return float(self._MAXIMUM_BUCKET_MS)


class _SessionMetrics:
    def __init__(self) -> None:
        self._capture_intervals = _TimingAccumulator()
        self._display_intervals = _TimingAccumulator()
        self._processing = _TimingAccumulator()
        self._end_to_end = _TimingAccumulator()
        self._temporal_inference = _TimingAccumulator()
        self._composition = _TimingAccumulator()
        self._dropped_tracking_frames = 0
        self._previous_capture_ns: int | None = None
        self._previous_display_ns: int | None = None
        self._first_display_ns: int | None = None
        self._displayed_frames = 0
        self._last_capture_interval_ms = 0.0
        self._initial_memory_bytes: int | None = None
        self._last_memory_bytes: int | None = None
        self._peak_memory_bytes = 0

    def observe_capture(self, frame: FramePacket) -> None:
        if self._previous_capture_ns is not None:
            self._last_capture_interval_ms = (
                frame.captured_at_ns - self._previous_capture_ns
            ) / 1_000_000
            self._capture_intervals.observe(self._last_capture_interval_ms)
        self._previous_capture_ns = frame.captured_at_ns

    def diagnostics(
        self,
        *,
        processed: ProcessedFrame,
        presented_at_ns: int,
        runtime: _RuntimeSnapshot,
        calibration: CalibrationView,
        clean_plate: CleanPlate | None,
        hand_observation: HandObservation | None,
        hand_debug_observation: HandObservation | None,
        dropped_hand_frames: int,
        lasso: LassoView,
        target_acquisition: TargetAcquisitionView,
        target_tracking: TargetTrackingView,
        vanish: VanishView,
        composition_ms: float,
        memory: ProcessMemory,
        fixture_recording_directory: Path | None,
    ) -> DisplayDiagnostics:
        end_to_end_ms = (presented_at_ns - processed.frame.captured_at_ns) / 1_000_000
        display_interval_ms = 0.0
        if self._previous_display_ns is not None:
            display_interval_ms = (presented_at_ns - self._previous_display_ns) / 1_000_000
            self._display_intervals.observe(display_interval_ms)
        if self._first_display_ns is None:
            self._first_display_ns = presented_at_ns
        self._previous_display_ns = presented_at_ns
        self._displayed_frames += 1
        self._processing.observe(processed.processing_ms)
        self._end_to_end.observe(end_to_end_ms)
        self._composition.observe(composition_ms)
        self._observe_memory(memory.current_process_bytes())
        self._dropped_tracking_frames = max(
            self._dropped_tracking_frames,
            target_tracking.dropped_frames,
        )
        return DisplayDiagnostics(
            configuration=runtime.configuration,
            fixture_recording_directory=fixture_recording_directory,
            capture_resolution=runtime.capture_resolution,
            canonical_resolution=runtime.canonical_resolution,
            dropped_capture_frames=runtime.dropped_capture_frames,
            dropped_processing_frames=runtime.dropped_processing_frames,
            dropped_display_frames=runtime.dropped_display_frames,
            dropped_tracking_frames=self._dropped_tracking_frames,
            capture_interval_ms=(self._last_capture_interval_ms),
            display_interval_ms=display_interval_ms,
            processing_ms=processed.processing_ms,
            end_to_end_ms=end_to_end_ms,
            stage_timings=self.stage_timings,
            calibration=calibration,
            clean_plate=clean_plate,
            hand_observation=hand_observation,
            hand_debug_observation=hand_debug_observation,
            dropped_hand_frames=dropped_hand_frames,
            lasso=lasso,
            target_acquisition=target_acquisition,
            target_tracking=target_tracking,
            vanish=vanish,
            presented_at_ns=presented_at_ns,
        )

    def result(
        self,
        *,
        displayed_frames: int,
        runtime: _RuntimeSnapshot,
        calibration: CleanPlateCalibration,
        hand_observation: HandObservation | None,
        dropped_hand_frames: int,
        lasso_events: tuple[LassoEvent, ...],
        target_acquisition_events: tuple[TargetAcquisitionEvent, ...],
        target_tracking_events: tuple[TargetTrackingEvent, ...],
        vanish_events: tuple[VanishEvent, ...],
    ) -> CameraSessionResult:
        return CameraSessionResult(
            displayed_frames=displayed_frames,
            dropped_capture_frames=runtime.dropped_capture_frames,
            dropped_processing_frames=runtime.dropped_processing_frames,
            dropped_display_frames=runtime.dropped_display_frames,
            dropped_tracking_frames=self._dropped_tracking_frames,
            capture_interval_p50_ms=self._capture_intervals.summary.p50,
            display_interval_p50_ms=self._display_intervals.summary.p50,
            processing_p50_ms=self._processing.summary.p50,
            end_to_end_p50_ms=self._end_to_end.summary.p50,
            end_to_end_p95_ms=self._end_to_end.summary.p95,
            stage_timings=self.stage_timings,
            displayed_fps=self._displayed_fps,
            peak_process_memory_bytes=self._peak_memory_bytes,
            process_memory_growth_bytes=self._memory_growth_bytes,
            session_state=calibration.view.session_state,
            target_selection_available=calibration.view.target_selection_available,
            clean_plate=calibration.clean_plate,
            hand_observation=hand_observation,
            dropped_hand_frames=dropped_hand_frames,
            events=calibration.events,
            lasso_events=lasso_events,
            target_acquisition_events=target_acquisition_events,
            target_tracking_events=target_tracking_events,
            vanish_events=vanish_events,
        )

    @property
    def stage_timings(self) -> StageTimings:
        return StageTimings(
            capture_to_display_ms=self._end_to_end.summary,
            temporal_inference_ms=self._temporal_inference.summary,
            processing_ms=self._processing.summary,
            composition_ms=self._composition.summary,
        )

    def observe_temporal_inference(self, inference_ms: float) -> None:
        self._temporal_inference.observe(inference_ms)

    def _observe_memory(self, current_bytes: int) -> None:
        if self._initial_memory_bytes is None:
            self._initial_memory_bytes = current_bytes
        self._last_memory_bytes = current_bytes
        self._peak_memory_bytes = max(self._peak_memory_bytes, current_bytes)

    @property
    def _memory_growth_bytes(self) -> int:
        if self._initial_memory_bytes is None or self._last_memory_bytes is None:
            return 0
        return self._last_memory_bytes - self._initial_memory_bytes

    @property
    def _displayed_fps(self) -> float:
        if self._first_display_ns is None or self._previous_display_ns is None:
            return 0.0
        elapsed_ns = self._previous_display_ns - self._first_display_ns
        return 0.0 if elapsed_ns <= 0 else (self._displayed_frames - 1) * 1e9 / elapsed_ns


class CameraSession:
    """Coordinates bounded capture, background processing, and main-thread display."""

    def __init__(
        self,
        *,
        configuration: CameraSessionConfig,
        source: CameraFrameSource,
        processor: FrameProcessor,
        display: CameraDisplay,
        clock: Callable[[], int] = time.monotonic_ns,
        calibration: CleanPlateCalibration | None = None,
        hand_observer: HandObserver | None = None,
        target_acquisition: TargetAcquirer | None = None,
        target_tracking: TargetTrackingCoordinator | None = None,
        vanish: VanishCoordinatorProtocol | None = None,
        memory: ProcessMemory | None = None,
        _fixture_recorder: _DevelopmentFixtureRecorder | None = None,
    ) -> None:
        self._configuration = configuration
        self._source = source
        self._processor = processor
        self._display = display
        self._clock = clock
        self._calibration = calibration
        self._hand_observer = hand_observer or NullHandObserver()
        self._target_acquisition = target_acquisition or NullTargetMaskAcquisition(
            configuration.target_acquisition
        )
        self._target_tracking = target_tracking or NullTargetTracking(configuration.target_tracking)
        self._vanish = vanish or VanishCoordinator(configuration.vanish)
        self._memory = memory or PeakProcessMemory()
        self._fixture_recorder = _fixture_recorder

    def run(self, *, initial_frame: FramePacket | None = None) -> CameraSessionResult:
        recorder = self._fixture_recorder
        processing_input: LatestValueSlot[FramePacket] = LatestValueSlot()
        display_output: LatestValueSlot[ProcessedFrame | _ProcessingFailure] = LatestValueSlot()
        worker = threading.Thread(
            target=self._process_latest,
            args=(processing_input, display_output),
            name="camera-frame-processor",
        )
        worker.start()
        debug = False
        displayed_frames = 0
        last_lasso_observation_frame_id: int | None = None
        handled_lasso_event_count = 0
        handled_acquisition_event_count = 0
        handled_vanish_event_count = 0
        handled_calibration_event_count = 0
        last_presented_tracking_result: tuple[int, int] | None = None
        pending_acquisition_frames: dict[int, FramePacket] = {}
        metrics = _SessionMetrics()
        calibration = self._calibration or CleanPlateCalibration(
            self._configuration.calibration,
            clock=self._clock,
        )
        lasso = LassoController(
            self._configuration.lasso,
            canonical_resolution=self._source.canonical_resolution,
        )
        completed = False
        try:
            if initial_frame is not None:
                metrics.observe_capture(initial_frame)
                self._hand_observer.submit(initial_frame)
                processing_input.publish(initial_frame)
                if recorder is not None:
                    recorder.record_frame(initial_frame)
            while True:
                command = self._display.poll()
                if recorder is not None and command is not CameraCommand.CONTINUE:
                    recorder.record_command(command.value, issued_at_ns=self._clock())
                if command is CameraCommand.QUIT:
                    completed = True
                    break
                if command is CameraCommand.CAPTURE_CLEAN_PLATE:
                    calibration.request_capture()
                if command is CameraCommand.RESET_SESSION:
                    lasso.cancel(LassoCancellationReason.RESET, cancelled_at_ns=self._clock())
                    self._target_acquisition.reset()
                    self._target_tracking.reset()
                    self._vanish.reset()
                    pending_acquisition_frames.clear()
                    last_presented_tracking_result = None
                    calibration.request_reset()
                if command is CameraCommand.CANCEL_LASSO:
                    lasso.cancel(LassoCancellationReason.ESCAPE, cancelled_at_ns=self._clock())
                if command is CameraCommand.TOGGLE_DEBUG:
                    debug = not debug

                frame = self._source.read(self._configuration.handoff_poll_seconds)
                if frame is not None:
                    metrics.observe_capture(frame)
                    calibration.observe(frame)
                    self._hand_observer.submit(frame)
                    processing_input.publish(frame)
                    if recorder is not None:
                        recorder.record_frame(frame)
                calibration.raise_if_failed()
                calibration_events = calibration.events
                for calibration_event in calibration_events[handled_calibration_event_count:]:
                    if recorder is not None and isinstance(calibration_event, CleanPlateCaptured):
                        recorder.record_clean_plate(
                            calibration_event.clean_plate.pixels,
                            accepted_at_ns=calibration.view.calibrated_at_ns or self._clock(),
                        )
                handled_calibration_event_count = len(calibration_events)
                self._hand_observer.raise_if_failed()
                latest_hand_observation = self._hand_observer.latest
                if latest_hand_observation is not None and (
                    last_lasso_observation_frame_id is None
                    or latest_hand_observation.source_frame_id > last_lasso_observation_frame_id
                ):
                    last_lasso_observation_frame_id = latest_hand_observation.source_frame_id
                    if (
                        calibration.view.target_selection_available
                        and self._target_acquisition.view.allows_lasso
                        and self._target_tracking.view.allows_lasso
                    ):
                        lasso.observe(latest_hand_observation)
                lasso_events = lasso.events
                for event in lasso_events[handled_lasso_event_count:]:
                    if isinstance(event, LassoCompleted):
                        if self._target_acquisition.begin(event.candidate):
                            pending_acquisition_frames.clear()
                            self._vanish.reset()
                handled_lasso_event_count = len(lasso_events)
                acquisition_events = self._target_acquisition.events
                for acquisition_event in acquisition_events[handled_acquisition_event_count:]:
                    if isinstance(acquisition_event, TargetMaskAccepted):
                        self._target_tracking.initialize(acquisition_event.acquisition)
                handled_acquisition_event_count = len(acquisition_events)
                if (
                    self._target_tracking.view.phase is TargetTrackingPhase.REJECTED
                    and self._target_acquisition.view.phase is TargetAcquisitionPhase.ACCEPTED
                ):
                    self._target_acquisition.reset()
                if frame is not None:
                    pending_acquisition_frames[frame.frame_id] = frame
                if self._target_acquisition.view.phase is TargetAcquisitionPhase.EVALUATING:
                    while len(pending_acquisition_frames) > MAX_PENDING_ACQUISITION_FRAMES:
                        del pending_acquisition_frames[min(pending_acquisition_frames)]
                    for pending_frame_id, pending_frame in tuple(
                        pending_acquisition_frames.items()
                    ):
                        hand_observation = self._hand_observer.observation_for(pending_frame_id)
                        if hand_observation is None:
                            continue
                        del pending_acquisition_frames[pending_frame_id]
                        self._target_acquisition.submit(
                            pending_frame,
                            visible_hand_mask(
                                hand_observation,
                                (pending_frame.bgr.shape[0], pending_frame.bgr.shape[1]),
                                self._configuration.target_acquisition,
                            ),
                        )
                else:
                    pending_acquisition_frames.clear()
                if frame is not None:
                    self._target_tracking.submit(frame)
                self._target_tracking.raise_if_failed()
                self._target_acquisition.raise_if_failed()

                outcome = display_output.receive(self._configuration.handoff_poll_seconds)
                if isinstance(outcome, _ProcessingFailure):
                    raise RuntimeError("camera frame processor failed") from outcome.error
                tracking = self._target_tracking.view
                tracking_result = tracking.result
                tracking_frame = tracking.result_frame
                if tracking_result is not None and tracking_frame is not None:
                    result_identity = (
                        tracking_result.frame_id,
                        tracking_result.captured_at_ns,
                    )
                    if result_identity != last_presented_tracking_result:
                        presented_at_ns = self._clock()
                        outcome = ProcessedFrame(
                            frame=tracking_frame,
                            processing_started_at_ns=(
                                presented_at_ns
                                if outcome is None
                                else outcome.processing_started_at_ns
                            ),
                            processing_finished_at_ns=(
                                presented_at_ns
                                if outcome is None
                                else outcome.processing_finished_at_ns
                            ),
                        )
                        last_presented_tracking_result = result_identity
                if outcome is None:
                    continue
                presented_at_ns = self._clock()
                hand_observation = self._hand_observer.observation_for(outcome.frame.frame_id)
                if hand_observation is not None and not hand_observation.is_for_frame(
                    outcome.frame
                ):
                    hand_observation = None
                if tracking_result is not None and is_result_for_frame(
                    tracking_result, outcome.frame
                ):
                    metrics.observe_temporal_inference(tracking_result.inference_ms)
                composition_started_at_ns = time.monotonic_ns()
                vanish_render = self._vanish.render(
                    outcome.frame,
                    tracking,
                    calibration.clean_plate,
                    presented_at_ns=presented_at_ns,
                    hand_observation=hand_observation,
                )
                composition_ms = (time.monotonic_ns() - composition_started_at_ns) / 1_000_000
                if vanish_render is not None:
                    outcome = ProcessedFrame(
                        frame=vanish_render.frame,
                        processing_started_at_ns=outcome.processing_started_at_ns,
                        processing_finished_at_ns=outcome.processing_finished_at_ns,
                    )
                elif self._vanish.view.requires_tracked_frame:
                    continue
                new_vanish_events = self._vanish.events[handled_vanish_event_count:]
                reveal_completed = any(
                    isinstance(event, RevealCompleted) for event in new_vanish_events
                )
                tracking_lost = any(isinstance(event, TrackingLost) for event in new_vanish_events)
                handled_vanish_event_count += len(new_vanish_events)
                diagnostics = metrics.diagnostics(
                    processed=outcome,
                    presented_at_ns=presented_at_ns,
                    runtime=self._runtime_snapshot(processing_input, display_output),
                    calibration=calibration.view,
                    clean_plate=calibration.clean_plate,
                    hand_observation=hand_observation,
                    hand_debug_observation=self._hand_observer.latest,
                    dropped_hand_frames=self._hand_observer.dropped_frames,
                    lasso=lasso.view,
                    target_acquisition=self._target_acquisition.view,
                    target_tracking=tracking,
                    vanish=self._vanish.view,
                    composition_ms=composition_ms,
                    memory=self._memory,
                    fixture_recording_directory=(None if recorder is None else recorder.directory),
                )
                self._display.show(outcome, diagnostics, debug=debug)
                displayed_frames += 1
                if reveal_completed:
                    self._target_acquisition.reset()
                    self._target_tracking.reset()
                    self._vanish.reset()
                    pending_acquisition_frames.clear()
                    last_presented_tracking_result = None
                if tracking_lost:
                    self._target_acquisition.reset()
                    self._target_tracking.reset()
                    pending_acquisition_frames.clear()
                    last_presented_tracking_result = None
        finally:
            processing_input.close()
            self._source.close()
            self._processor.request_stop()
            worker.join()
            display_output.close()
            self._processor.close()
            self._hand_observer.close()
            self._vanish.close()
            self._target_tracking.close()
            self._target_acquisition.close()
            self._display.close()
            calibration.close()
            if recorder is not None:
                for calibration_event in calibration.events[handled_calibration_event_count:]:
                    if isinstance(calibration_event, CleanPlateCaptured):
                        recorder.record_clean_plate(
                            calibration_event.clean_plate.pixels,
                            accepted_at_ns=calibration.view.calibrated_at_ns or self._clock(),
                        )
                if completed:
                    try:
                        recorder.close()
                    except BaseException:
                        recorder.abort()
                        raise
                else:
                    recorder.abort()
        return metrics.result(
            displayed_frames=displayed_frames,
            runtime=self._runtime_snapshot(processing_input, display_output),
            calibration=calibration,
            hand_observation=self._hand_observer.latest,
            dropped_hand_frames=self._hand_observer.dropped_frames,
            lasso_events=lasso.events,
            target_acquisition_events=self._target_acquisition.events,
            target_tracking_events=self._target_tracking.events,
            vanish_events=self._vanish.events,
        )

    def _runtime_snapshot(
        self,
        processing_input: LatestValueSlot[FramePacket],
        display_output: LatestValueSlot[ProcessedFrame | _ProcessingFailure],
    ) -> _RuntimeSnapshot:
        return _RuntimeSnapshot(
            configuration=self._configuration,
            capture_resolution=self._source.capture_resolution,
            canonical_resolution=self._source.canonical_resolution,
            dropped_capture_frames=self._source.dropped_capture_frames,
            dropped_processing_frames=processing_input.dropped_values,
            dropped_display_frames=display_output.dropped_values,
        )

    def _process_latest(
        self,
        processing_input: LatestValueSlot[FramePacket],
        display_output: LatestValueSlot[ProcessedFrame | _ProcessingFailure],
    ) -> None:
        try:
            while (frame := processing_input.receive()) is not None:
                started_at_ns = self._clock()
                processed = self._processor.process(frame)
                if (
                    processed.frame_id != frame.frame_id
                    or processed.captured_at_ns != frame.captured_at_ns
                ):
                    raise RuntimeError("processor result does not match its source frame")
                display_output.publish(
                    ProcessedFrame(
                        frame=processed,
                        processing_started_at_ns=started_at_ns,
                        processing_finished_at_ns=self._clock(),
                    )
                )
        except BaseException as error:
            display_output.publish(_ProcessingFailure(error))


def write_camera_session_report(result: CameraSessionResult, path: Path) -> None:
    """Write one explicit numerical live-Vanish report without retaining frame data."""

    output = path.resolve()
    if output.exists():
        raise FileExistsError(f"camera session report already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    document = {
        "schema_version": 1,
        "displayed_frames": result.displayed_frames,
        "displayed_fps": result.displayed_fps,
        "stage_timings": asdict(result.stage_timings),
        "dropped_frames": {
            "capture": result.dropped_capture_frames,
            "processing": result.dropped_processing_frames,
            "display": result.dropped_display_frames,
            "tracking": result.dropped_tracking_frames,
            "hands": result.dropped_hand_frames,
        },
        "memory": {
            "peak_process_bytes": result.peak_process_memory_bytes,
            "growth_bytes": result.process_memory_growth_bytes,
        },
    }
    temporary = output.with_name(f".{output.name}.part")
    try:
        temporary.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")
        temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)
