from __future__ import annotations

import threading
import time
from collections.abc import Callable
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


class CalibrationRejectionReason(Enum):
    MOTION_OR_SCENE_INSTABILITY = "motion-or-scene-instability"
    IMAGE_TOO_BLURRY = "image-too-blurry"
    EXPOSURE_INSTABILITY = "exposure-instability"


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


@dataclass(frozen=True, eq=False)
class CleanPlate:
    pixels: NDArray[np.uint8]
    measurements: CalibrationMeasurements

    def __post_init__(self) -> None:
        if self.pixels.dtype != np.uint8 or self.pixels.ndim != 3 or self.pixels.shape[2] != 3:
            raise ValueError("Clean Plate pixels must be an HxWx3 uint8 BGR image")
        owned_pixels = self.pixels.copy()
        owned_pixels.setflags(write=False)
        object.__setattr__(self, "pixels", owned_pixels)


@dataclass(frozen=True)
class CleanPlateCaptureRequested:
    burst_size: int


@dataclass(frozen=True)
class CleanPlateCaptureRejected:
    reasons: tuple[CalibrationRejectionReason, ...]
    measurements: CalibrationMeasurements


@dataclass(frozen=True)
class CleanPlateCaptured:
    clean_plate: CleanPlate


@dataclass(frozen=True)
class ResetRequested:
    pass


CalibrationEvent = (
    CleanPlateCaptureRequested | CleanPlateCaptureRejected | CleanPlateCaptured | ResetRequested
)


@dataclass(frozen=True)
class CalibrationView:
    session_state: SessionState
    phase: CalibrationPhase
    captured_frames: int
    configuration: CalibrationConfig
    target_selection_available: bool
    calibrated_at_ns: int | None
    measurements: CalibrationMeasurements | None = None
    rejection_reasons: tuple[CalibrationRejectionReason, ...] = ()


@dataclass(frozen=True)
class CleanPlateValidationResult:
    clean_plate: CleanPlate | None
    measurements: CalibrationMeasurements
    rejection_reasons: tuple[CalibrationRejectionReason, ...]


@dataclass(frozen=True)
class _CalibrationValidation:
    burst: tuple[NDArray[np.uint8], ...]
    generation: int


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

        reasons: list[CalibrationRejectionReason] = []
        if measurements.motion_score > self._configuration.maximum_motion_score:
            reasons.append(CalibrationRejectionReason.MOTION_OR_SCENE_INSTABILITY)
        if measurements.minimum_sharpness_score < self._configuration.minimum_sharpness_score:
            reasons.append(CalibrationRejectionReason.IMAGE_TOO_BLURRY)
        if measurements.exposure_range > self._configuration.maximum_exposure_range:
            reasons.append(CalibrationRejectionReason.EXPOSURE_INSTABILITY)
        if reasons:
            return CleanPlateValidationResult(None, measurements, tuple(reasons))

        pixels = np.median(np.stack(frames), axis=0).astype(np.uint8)
        return CleanPlateValidationResult(CleanPlate(pixels, measurements), measurements, ())


class CleanPlateCalibration:
    """Own asynchronous calibration state, its frozen plate, and public events."""

    def __init__(
        self,
        configuration: CalibrationConfig,
        *,
        validator: CleanPlateValidator | None = None,
        clock: Callable[[], int] = time.monotonic_ns,
    ) -> None:
        self._configuration = configuration
        self._validator = validator or CleanPlateValidator(configuration)
        self._clock = clock
        self._lock = threading.Lock()
        self._phase = CalibrationPhase.WAITING
        self._burst: list[NDArray[np.uint8]] = []
        self._clean_plate: CleanPlate | None = None
        self._measurements: CalibrationMeasurements | None = None
        self._rejection_reasons: tuple[CalibrationRejectionReason, ...] = ()
        self._events: list[CalibrationEvent] = []
        self._validation_worker: threading.Thread | None = None
        self._pending_validation: _CalibrationValidation | None = None
        self._generation = 0
        self._failure: BaseException | None = None
        self._calibrated_at_ns: int | None = None

    def request_capture(self) -> bool:
        with self._lock:
            if self._phase not in (CalibrationPhase.WAITING, CalibrationPhase.REJECTED):
                return False
            self._phase = CalibrationPhase.CAPTURING
            self._burst.clear()
            self._measurements = None
            self._rejection_reasons = ()
            self._calibrated_at_ns = None
            self._failure = None
            self._events.append(CleanPlateCaptureRequested(self._configuration.burst_size))
            return True

    def request_reset(self) -> None:
        with self._lock:
            self._generation += 1
            self._phase = CalibrationPhase.WAITING
            self._burst.clear()
            self._pending_validation = None
            self._clean_plate = None
            self._measurements = None
            self._rejection_reasons = ()
            self._calibrated_at_ns = None
            self._failure = None
            self._events.append(ResetRequested())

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
                validation = _CalibrationValidation(burst, self._generation)
                if self._validation_worker is None:
                    worker = threading.Thread(
                        target=self._validate,
                        args=(validation,),
                        name="clean-plate-validator",
                    )
                    self._validation_worker = worker
                else:
                    self._pending_validation = validation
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
                configuration=self._configuration,
                target_selection_available=state is SessionState.READY,
                calibrated_at_ns=self._calibrated_at_ns,
                measurements=self._measurements,
                rejection_reasons=self._rejection_reasons,
            )

    @property
    def clean_plate(self) -> CleanPlate | None:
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

    def _validate(self, validation: _CalibrationValidation) -> None:
        while True:
            try:
                result = self._validator.validate(validation.burst)
            except BaseException as error:
                with self._lock:
                    if validation.generation == self._generation:
                        self._failure = error
            else:
                with self._lock:
                    if (
                        validation.generation == self._generation
                        and self._phase is CalibrationPhase.VALIDATING
                    ):
                        self._publish_validation(result)
            with self._lock:
                pending = self._pending_validation
                self._pending_validation = None
                if pending is None:
                    self._validation_worker = None
                    return
            validation = pending

    def _publish_validation(self, result: CleanPlateValidationResult) -> None:
        self._measurements = result.measurements
        self._rejection_reasons = result.rejection_reasons
        if result.clean_plate is None:
            self._phase = CalibrationPhase.REJECTED
            self._events.append(
                CleanPlateCaptureRejected(result.rejection_reasons, result.measurements)
            )
            return
        self._clean_plate = result.clean_plate
        self._calibrated_at_ns = self._clock()
        self._phase = CalibrationPhase.CALIBRATED
        self._events.append(CleanPlateCaptured(result.clean_plate))
