from __future__ import annotations

import threading
from dataclasses import dataclass
from enum import Enum

import cv2
import numpy as np
from numpy.typing import NDArray

from magicians_eraser.temporal import FramePacket


class SessionState(Enum):
    CALIBRATING = "calibrating"
    READY = "ready"


class CalibrationPhase(Enum):
    WAITING = "waiting"
    CAPTURING = "capturing"
    VALIDATING = "validating"
    REJECTED = "rejected"
    CALIBRATED = "calibrated"


@dataclass(frozen=True)
class CalibrationConfig:
    burst_size: int = 12
    maximum_motion_score: float = 4.0
    minimum_sharpness_score: float = 35.0
    maximum_exposure_range: float = 8.0

    def __post_init__(self) -> None:
        if self.burst_size < 3:
            raise ValueError("calibration burst must contain at least three frames")
        if self.maximum_motion_score < 0:
            raise ValueError("maximum calibration motion score must not be negative")
        if self.minimum_sharpness_score < 0:
            raise ValueError("minimum calibration sharpness score must not be negative")
        if self.maximum_exposure_range < 0:
            raise ValueError("maximum calibration exposure range must not be negative")


@dataclass(frozen=True)
class CalibrationMeasurements:
    motion_score: float
    minimum_sharpness_score: float
    exposure_range: float


@dataclass(frozen=True)
class CleanPlateCaptureRequested:
    burst_size: int


@dataclass(frozen=True)
class CleanPlateCaptureRejected:
    reasons: tuple[str, ...]
    measurements: CalibrationMeasurements


@dataclass(frozen=True)
class CleanPlateCaptured:
    clean_plate: NDArray[np.uint8]
    measurements: CalibrationMeasurements


CalibrationEvent = CleanPlateCaptureRequested | CleanPlateCaptureRejected | CleanPlateCaptured


@dataclass(frozen=True)
class CalibrationView:
    session_state: SessionState
    phase: CalibrationPhase
    captured_frames: int
    burst_size: int
    message: str
    target_selection_available: bool
    measurements: CalibrationMeasurements | None = None
    rejection_reasons: tuple[str, ...] = ()


@dataclass(frozen=True)
class CleanPlateValidationResult:
    clean_plate: NDArray[np.uint8] | None
    measurements: CalibrationMeasurements
    rejection_reasons: tuple[str, ...]


class CleanPlateValidator:
    """Validate one bounded burst and produce its robust representative plate."""

    def __init__(self, configuration: CalibrationConfig) -> None:
        self._configuration = configuration

    def validate(self, frames: tuple[NDArray[np.uint8], ...]) -> CleanPlateValidationResult:
        if len(frames) != self._configuration.burst_size:
            raise ValueError("calibration burst has an unexpected frame count")
        geometry = frames[0].shape
        if any(frame.dtype != np.uint8 or frame.shape != geometry for frame in frames):
            raise ValueError("calibration frames must have consistent uint8 BGR geometry")

        gray_frames = tuple(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) for frame in frames)
        motion_score = max(
            float(cv2.mean(cv2.absdiff(previous, current))[0])
            for previous, current in zip(gray_frames, gray_frames[1:])
        )
        sharpness_scores = tuple(
            float(cv2.Laplacian(frame, cv2.CV_64F).var()) for frame in gray_frames
        )
        luminance = tuple(float(cv2.mean(frame)[0]) for frame in gray_frames)
        measurements = CalibrationMeasurements(
            motion_score=motion_score,
            minimum_sharpness_score=min(sharpness_scores),
            exposure_range=max(luminance) - min(luminance),
        )

        reasons: list[str] = []
        if measurements.motion_score > self._configuration.maximum_motion_score:
            reasons.append("motion or scene instability")
        if measurements.minimum_sharpness_score < self._configuration.minimum_sharpness_score:
            reasons.append("image is too blurry")
        if measurements.exposure_range > self._configuration.maximum_exposure_range:
            reasons.append("exposure instability")
        if reasons:
            return CleanPlateValidationResult(None, measurements, tuple(reasons))

        clean_plate = np.median(np.stack(frames), axis=0).astype(np.uint8)
        clean_plate.setflags(write=False)
        return CleanPlateValidationResult(clean_plate, measurements, ())


class CleanPlateCalibration:
    """Own asynchronous calibration state, its frozen plate, and public events."""

    def __init__(
        self,
        configuration: CalibrationConfig,
        *,
        validator: CleanPlateValidator | None = None,
    ) -> None:
        self._configuration = configuration
        self._validator = validator or CleanPlateValidator(configuration)
        self._lock = threading.Lock()
        self._phase = CalibrationPhase.WAITING
        self._burst: list[NDArray[np.uint8]] = []
        self._clean_plate: NDArray[np.uint8] | None = None
        self._measurements: CalibrationMeasurements | None = None
        self._rejection_reasons: tuple[str, ...] = ()
        self._events: list[CalibrationEvent] = []
        self._validation_worker: threading.Thread | None = None
        self._failure: BaseException | None = None

    def request_capture(self) -> bool:
        with self._lock:
            if self._phase not in (CalibrationPhase.WAITING, CalibrationPhase.REJECTED):
                return False
            self._phase = CalibrationPhase.CAPTURING
            self._burst.clear()
            self._measurements = None
            self._rejection_reasons = ()
            self._events.append(CleanPlateCaptureRequested(self._configuration.burst_size))
            return True

    def observe(self, frame: FramePacket) -> None:
        worker: threading.Thread | None = None
        with self._lock:
            if self._phase is not CalibrationPhase.CAPTURING:
                return
            self._burst.append(frame.bgr.copy())
            if len(self._burst) == self._configuration.burst_size:
                burst = tuple(self._burst)
                self._burst.clear()
                self._phase = CalibrationPhase.VALIDATING
                worker = threading.Thread(
                    target=self._validate,
                    args=(burst,),
                    name="clean-plate-validator",
                )
                self._validation_worker = worker
        if worker is not None:
            worker.start()

    @property
    def view(self) -> CalibrationView:
        with self._lock:
            state = (
                SessionState.READY
                if self._phase is CalibrationPhase.CALIBRATED
                else SessionState.CALIBRATING
            )
            return CalibrationView(
                session_state=state,
                phase=self._phase,
                captured_frames=len(self._burst),
                burst_size=self._configuration.burst_size,
                message=_message(self._phase, len(self._burst), self._configuration.burst_size),
                target_selection_available=state is SessionState.READY,
                measurements=self._measurements,
                rejection_reasons=self._rejection_reasons,
            )

    @property
    def clean_plate(self) -> NDArray[np.uint8] | None:
        with self._lock:
            return self._clean_plate

    @property
    def events(self) -> tuple[CalibrationEvent, ...]:
        with self._lock:
            return tuple(self._events)

    def close(self) -> None:
        with self._lock:
            worker = self._validation_worker
        if worker is not None:
            worker.join()
        self.raise_if_failed()

    def raise_if_failed(self) -> None:
        with self._lock:
            failure = self._failure
        if failure is not None:
            raise RuntimeError("Clean Plate validation failed") from failure

    def _validate(self, burst: tuple[NDArray[np.uint8], ...]) -> None:
        try:
            result = self._validator.validate(burst)
        except BaseException as error:
            with self._lock:
                self._failure = error
            return
        with self._lock:
            self._measurements = result.measurements
            self._rejection_reasons = result.rejection_reasons
            if result.clean_plate is None:
                self._phase = CalibrationPhase.REJECTED
                self._events.append(
                    CleanPlateCaptureRejected(result.rejection_reasons, result.measurements)
                )
                return
            self._clean_plate = result.clean_plate
            self._phase = CalibrationPhase.CALIBRATED
            self._events.append(CleanPlateCaptured(result.clean_plate, result.measurements))


def _message(phase: CalibrationPhase, captured_frames: int, burst_size: int) -> str:
    if phase is CalibrationPhase.WAITING:
        return "Remove the Target, then press c to capture the Clean Plate"
    if phase is CalibrationPhase.CAPTURING:
        return f"Capturing Clean Plate {captured_frames}/{burst_size} — hold still"
    if phase is CalibrationPhase.VALIDATING:
        return "Validating Clean Plate — hold still"
    if phase is CalibrationPhase.REJECTED:
        return "Calibration rejected — Retry with a still, well-lit scene"
    return "Calibrated"
