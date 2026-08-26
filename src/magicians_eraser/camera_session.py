from __future__ import annotations

import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from statistics import median
from typing import Protocol

from magicians_eraser.calibration import (
    CalibrationConfig,
    CalibrationEvent,
    CalibrationView,
    CleanPlate,
    CleanPlateCalibration,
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
from magicians_eraser.live_io import LatestValueSlot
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
from magicians_eraser.temporal import FramePacket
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
class DisplayDiagnostics:
    configuration: CameraSessionConfig
    capture_resolution: tuple[int, int]
    canonical_resolution: tuple[int, int]
    dropped_capture_frames: int
    dropped_processing_frames: int
    dropped_display_frames: int
    capture_interval_ms: float
    display_interval_ms: float
    processing_ms: float
    end_to_end_ms: float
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
    capture_interval_p50_ms: float
    display_interval_p50_ms: float
    processing_p50_ms: float
    end_to_end_p50_ms: float
    end_to_end_p95_ms: float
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


class _SessionMetrics:
    def __init__(self) -> None:
        self._capture_intervals_ms: list[float] = []
        self._display_intervals_ms: list[float] = []
        self._processing_ms: list[float] = []
        self._end_to_end_ms: list[float] = []
        self._previous_capture_ns: int | None = None
        self._previous_display_ns: int | None = None

    def observe_capture(self, frame: FramePacket) -> None:
        if self._previous_capture_ns is not None:
            self._capture_intervals_ms.append(
                (frame.captured_at_ns - self._previous_capture_ns) / 1_000_000
            )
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
    ) -> DisplayDiagnostics:
        end_to_end_ms = (presented_at_ns - processed.frame.captured_at_ns) / 1_000_000
        display_interval_ms = 0.0
        if self._previous_display_ns is not None:
            display_interval_ms = (presented_at_ns - self._previous_display_ns) / 1_000_000
            self._display_intervals_ms.append(display_interval_ms)
        self._previous_display_ns = presented_at_ns
        self._processing_ms.append(processed.processing_ms)
        self._end_to_end_ms.append(end_to_end_ms)
        return DisplayDiagnostics(
            configuration=runtime.configuration,
            capture_resolution=runtime.capture_resolution,
            canonical_resolution=runtime.canonical_resolution,
            dropped_capture_frames=runtime.dropped_capture_frames,
            dropped_processing_frames=runtime.dropped_processing_frames,
            dropped_display_frames=runtime.dropped_display_frames,
            capture_interval_ms=(
                self._capture_intervals_ms[-1] if self._capture_intervals_ms else 0.0
            ),
            display_interval_ms=display_interval_ms,
            processing_ms=processed.processing_ms,
            end_to_end_ms=end_to_end_ms,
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
            capture_interval_p50_ms=_p50(self._capture_intervals_ms),
            display_interval_p50_ms=_p50(self._display_intervals_ms),
            processing_p50_ms=_p50(self._processing_ms),
            end_to_end_p50_ms=_p50(self._end_to_end_ms),
            end_to_end_p95_ms=_percentile(self._end_to_end_ms, 0.95),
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

    def run(self, *, initial_frame: FramePacket | None = None) -> CameraSessionResult:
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
        if initial_frame is not None:
            metrics.observe_capture(initial_frame)
            self._hand_observer.submit(initial_frame)
            processing_input.publish(initial_frame)
        try:
            while True:
                command = self._display.poll()
                if command is CameraCommand.QUIT:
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
                calibration.raise_if_failed()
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
                vanish_render = self._vanish.render(
                    outcome.frame,
                    tracking,
                    calibration.clean_plate,
                    presented_at_ns=presented_at_ns,
                    hand_observation=hand_observation,
                )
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


def _p50(samples: list[float]) -> float:
    return float(median(samples)) if samples else 0.0


def _percentile(samples: list[float], fraction: float) -> float:
    if not samples:
        return 0.0
    ordered = sorted(samples)
    position = (len(ordered) - 1) * fraction
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight
