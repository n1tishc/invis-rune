from __future__ import annotations

import threading
from dataclasses import dataclass
from enum import Enum
from typing import Protocol

from magicians_eraser.live_io import LatestValueSlot
from magicians_eraser.target_acquisition import TargetAcquisitionInput
from magicians_eraser.temporal import (
    FramePacket,
    MaskResult,
    TargetId,
    TemporalSegmenter,
    owned_binary_mask,
)

MAX_RETAINED_TRACKING_EVENTS = 3


class TargetTrackingPhase(Enum):
    IDLE = "idle"
    INITIALIZING = "initializing"
    TRACKING = "tracking"
    REJECTED = "rejected"


class TargetTrackingFailureReason(Enum):
    INITIALIZATION_FAILED = "initialization-failed"
    UNRELATED_RESULT = "unrelated-result"
    STALE_RESULT = "stale-result"
    INVALID_MASK = "invalid-mask"


@dataclass(frozen=True)
class TargetTrackingConfig:
    backend_name: str = "edgetam"

    def __post_init__(self) -> None:
        if not self.backend_name:
            raise ValueError("Target tracking backend name must not be empty")


@dataclass(frozen=True)
class TargetInitializationStarted:
    target_id: TargetId
    acquisition: TargetAcquisitionInput


@dataclass(frozen=True)
class TargetInitialized:
    target_id: TargetId
    result: MaskResult


@dataclass(frozen=True)
class TargetTracked:
    target_id: TargetId
    result: MaskResult


@dataclass(frozen=True)
class TargetTrackingRejected:
    target_id: TargetId | None
    reason: TargetTrackingFailureReason


TargetTrackingEvent = (
    TargetInitializationStarted | TargetInitialized | TargetTracked | TargetTrackingRejected
)


@dataclass(frozen=True)
class TargetTrackingView:
    phase: TargetTrackingPhase
    configuration: TargetTrackingConfig
    target_id: TargetId | None
    result: MaskResult | None
    result_frame: FramePacket | None
    failure_reason: TargetTrackingFailureReason | None
    dropped_frames: int

    @property
    def presentation_message(self) -> str | None:
        if self.phase is TargetTrackingPhase.INITIALIZING:
            return "Keep the Target still — initializing temporal tracking"
        if self.phase is TargetTrackingPhase.TRACKING:
            return "Target locked"
        if self.phase is TargetTrackingPhase.REJECTED:
            return "Try the lasso again"
        return None

    @property
    def allows_lasso(self) -> bool:
        return self.phase in (TargetTrackingPhase.IDLE, TargetTrackingPhase.REJECTED)


@dataclass(frozen=True)
class _InitializationRequest:
    generation: int
    target_id: TargetId
    acquisition: TargetAcquisitionInput


@dataclass(frozen=True)
class _TrackingRequest:
    generation: int
    target_id: TargetId
    frame: FramePacket


class TargetTrackingCoordinator(Protocol):
    @property
    def view(self) -> TargetTrackingView: ...

    @property
    def events(self) -> tuple[TargetTrackingEvent, ...]: ...

    def initialize(self, acquisition: TargetAcquisitionInput) -> bool: ...

    def submit(self, frame: FramePacket) -> bool: ...

    def reset(self) -> None: ...

    def raise_if_failed(self) -> None: ...

    def close(self) -> None: ...


class NullTargetTracking:
    def __init__(self, configuration: TargetTrackingConfig = TargetTrackingConfig()) -> None:
        self._view = TargetTrackingView(
            phase=TargetTrackingPhase.IDLE,
            configuration=configuration,
            target_id=None,
            result=None,
            result_frame=None,
            failure_reason=None,
            dropped_frames=0,
        )

    @property
    def view(self) -> TargetTrackingView:
        return self._view

    @property
    def events(self) -> tuple[TargetTrackingEvent, ...]:
        return ()

    def initialize(self, acquisition: TargetAcquisitionInput) -> bool:
        del acquisition
        return False

    def submit(self, frame: FramePacket) -> bool:
        del frame
        return False

    def reset(self) -> None:
        pass

    def raise_if_failed(self) -> None:
        pass

    def close(self) -> None:
        pass


class TargetTracker:
    """Owns one temporal Target identity from validated-mask initialization onward."""

    def __init__(
        self,
        segmenter: TemporalSegmenter,
        configuration: TargetTrackingConfig = TargetTrackingConfig(),
        *,
        close_segmenter: bool = True,
    ) -> None:
        self._segmenter = segmenter
        self._configuration = configuration
        self._close_segmenter = close_segmenter
        self._input: LatestValueSlot[_InitializationRequest | _TrackingRequest] = LatestValueSlot()
        self._state_lock = threading.Lock()
        self._segmenter_lock = threading.Lock()
        self._phase = TargetTrackingPhase.IDLE
        self._target_id: TargetId | None = None
        self._result: MaskResult | None = None
        self._result_frame: FramePacket | None = None
        self._failure_reason: TargetTrackingFailureReason | None = None
        self._events: list[TargetTrackingEvent] = []
        self._generation = 0
        self._next_target_sequence = 1
        self._failure: BaseException | None = None
        self._closed = False
        self._worker = threading.Thread(target=self._track_latest, name="temporal-target-tracker")
        self._worker.start()

    @property
    def view(self) -> TargetTrackingView:
        with self._state_lock:
            return TargetTrackingView(
                phase=self._phase,
                configuration=self._configuration,
                target_id=self._target_id,
                result=self._result,
                result_frame=self._result_frame,
                failure_reason=self._failure_reason,
                dropped_frames=self._input.dropped_values,
            )

    @property
    def events(self) -> tuple[TargetTrackingEvent, ...]:
        with self._state_lock:
            return tuple(self._events)

    def initialize(self, acquisition: TargetAcquisitionInput) -> bool:
        with self._state_lock:
            if self._phase not in (TargetTrackingPhase.IDLE, TargetTrackingPhase.REJECTED):
                return False
            self._generation += 1
            target_id = f"target-{self._next_target_sequence}"
            self._next_target_sequence += 1
            self._phase = TargetTrackingPhase.INITIALIZING
            self._target_id = target_id
            self._result = None
            self._result_frame = None
            self._failure_reason = None
            self._events.clear()
            self._append_event(TargetInitializationStarted(target_id, acquisition))
            generation = self._generation
        self._input.publish(_InitializationRequest(generation, target_id, acquisition))
        return True

    def submit(self, frame: FramePacket) -> bool:
        with self._state_lock:
            if self._phase is not TargetTrackingPhase.TRACKING or self._target_id is None:
                return False
            request = _TrackingRequest(self._generation, self._target_id, frame)
        self._input.publish(request)
        return True

    def reset(self) -> None:
        with self._state_lock:
            self._generation += 1
            self._phase = TargetTrackingPhase.IDLE
            self._target_id = None
            self._result = None
            self._result_frame = None
            self._failure_reason = None
        with self._segmenter_lock:
            self._segmenter.reset()

    def raise_if_failed(self) -> None:
        with self._state_lock:
            failure = self._failure
        if failure is not None:
            raise RuntimeError("Target tracking failed") from failure

    def close(self) -> None:
        if self._closed:
            return
        self._input.close()
        self._worker.join()
        if self._close_segmenter:
            with self._segmenter_lock:
                self._segmenter.close()
        self._closed = True
        self.raise_if_failed()

    def _track_latest(self) -> None:
        try:
            while (request := self._input.receive()) is not None:
                self._track(request)
        except BaseException as error:
            with self._state_lock:
                self._failure = error

    def _track(self, request: _InitializationRequest | _TrackingRequest) -> None:
        try:
            with self._segmenter_lock:
                result = (
                    self._segmenter.initialize(
                        request.acquisition.frame,
                        request.target_id,
                        request.acquisition.mask,
                    )
                    if isinstance(request, _InitializationRequest)
                    else self._segmenter.track(request.frame)
                )
        except Exception:
            self._reject(request, TargetTrackingFailureReason.INITIALIZATION_FAILED)
            return

        frame = (
            request.acquisition.frame
            if isinstance(request, _InitializationRequest)
            else request.frame
        )
        reason = _result_failure_reason(result, frame, request.target_id)
        if reason is not None:
            self._reject(request, reason)
            return
        with self._state_lock:
            if request.generation != self._generation or request.target_id != self._target_id:
                return
            self._result = result
            self._result_frame = frame
            if isinstance(request, _InitializationRequest):
                self._phase = TargetTrackingPhase.TRACKING
                self._append_event(TargetInitialized(request.target_id, result))
            else:
                self._append_event(TargetTracked(request.target_id, result))

    def _reject(
        self,
        request: _InitializationRequest | _TrackingRequest,
        reason: TargetTrackingFailureReason,
    ) -> None:
        with self._state_lock:
            if request.generation != self._generation or request.target_id != self._target_id:
                return
            self._generation += 1
            self._phase = TargetTrackingPhase.REJECTED
            self._target_id = None
            self._result = None
            self._result_frame = None
            self._failure_reason = reason
            self._append_event(TargetTrackingRejected(request.target_id, reason))
        with self._segmenter_lock:
            self._segmenter.reset()

    def _append_event(self, event: TargetTrackingEvent) -> None:
        if isinstance(event, TargetTracked):
            self._events[:] = [
                previous for previous in self._events if not isinstance(previous, TargetTracked)
            ]
        self._events.append(event)
        del self._events[:-MAX_RETAINED_TRACKING_EVENTS]


def _result_failure_reason(
    result: MaskResult,
    frame: FramePacket,
    target_id: TargetId,
) -> TargetTrackingFailureReason | None:
    if result.target_id != target_id:
        return TargetTrackingFailureReason.UNRELATED_RESULT
    if result.frame_id != frame.frame_id or result.captured_at_ns != frame.captured_at_ns:
        return TargetTrackingFailureReason.STALE_RESULT
    try:
        owned_binary_mask(result.mask, (frame.bgr.shape[0], frame.bgr.shape[1]))
    except ValueError:
        return TargetTrackingFailureReason.INVALID_MASK
    return None
