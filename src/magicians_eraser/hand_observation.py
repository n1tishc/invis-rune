from __future__ import annotations

import math
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Protocol, Self

import cv2
import numpy as np

from magicians_eraser.live_io import LatestValueSlot
from magicians_eraser.temporal import FramePacket

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_HAND_MODEL_PATH = PROJECT_ROOT / ".models" / "mediapipe" / "hand_landmarker.task"
INDEX_FINGER_TIP_LANDMARK_INDEX = 8


class Handedness(Enum):
    LEFT = "left"
    RIGHT = "right"
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class NormalizedLandmark:
    x: float
    y: float
    z: float


@dataclass(frozen=True)
class DetectedHand:
    handedness: Handedness
    handedness_score: float
    landmarks: tuple[NormalizedLandmark, ...]

    def __post_init__(self) -> None:
        if len(self.landmarks) != 21:
            raise ValueError("a detected hand must contain 21 landmarks")


@dataclass(frozen=True)
class HandIdentity:
    sequence: int

    def __str__(self) -> str:
        return f"hand-{self.sequence}"


@dataclass(frozen=True)
class ObservedHand:
    hand_id: HandIdentity
    handedness: Handedness
    handedness_score: float
    landmarks: tuple[NormalizedLandmark, ...]
    pinch_ratio: float
    pinching: bool
    open_palm: bool


@dataclass(frozen=True)
class HandObservation:
    source_frame_id: int
    source_captured_at_ns: int
    observed_at_ns: int
    hands: tuple[ObservedHand, ...]

    @property
    def callback_ms(self) -> float:
        return (self.observed_at_ns - self.source_captured_at_ns) / 1_000_000

    def is_for_frame(self, frame: FramePacket) -> bool:
        return (
            self.source_frame_id,
            self.source_captured_at_ns,
        ) == (frame.frame_id, frame.captured_at_ns)


@dataclass(frozen=True)
class HandObservationConfig:
    pinch_on_ratio: float = 0.35
    pinch_off_ratio: float = 0.50
    stable_frames: int = 3
    identity_maximum_wrist_distance: float = 0.30

    def __post_init__(self) -> None:
        if self.pinch_on_ratio <= 0:
            raise ValueError("pinch-on ratio must be positive")
        if self.pinch_off_ratio <= self.pinch_on_ratio:
            raise ValueError("pinch-off ratio must exceed the pinch-on ratio")
        if self.stable_frames < 1:
            raise ValueError("stable frame count must be positive")
        if self.identity_maximum_wrist_distance <= 0:
            raise ValueError("identity wrist distance must be positive")


@dataclass
class _HandTrack:
    hand_id: HandIdentity
    handedness: Handedness
    wrist: NormalizedLandmark
    pinching: bool = False
    candidate_state: bool = False
    candidate_frames: int = 0


class HandObservationTracker:
    """Turns timestamped landmark detections into stable per-session hand observations."""

    def __init__(self, configuration: HandObservationConfig = HandObservationConfig()) -> None:
        self._configuration = configuration
        self._tracks: dict[HandIdentity, _HandTrack] = {}
        self._next_identity = 1
        self._latest: HandObservation | None = None

    @property
    def latest(self) -> HandObservation | None:
        return self._latest

    def observe(
        self,
        *,
        source_frame_id: int,
        source_captured_at_ns: int,
        observed_at_ns: int,
        detections: tuple[DetectedHand, ...],
    ) -> HandObservation:
        if self._latest is not None and source_frame_id <= self._latest.source_frame_id:
            return self._latest
        if len(detections) > 2:
            raise ValueError("at most two hands may be observed")

        assignments = self._assign_tracks(detections)
        observed_hands: list[ObservedHand] = []
        next_tracks: dict[HandIdentity, _HandTrack] = {}
        for detection, track in assignments:
            pinch_ratio = _pinch_ratio(detection.landmarks)
            candidate = (
                pinch_ratio <= self._configuration.pinch_on_ratio
                if not track.pinching
                else pinch_ratio < self._configuration.pinch_off_ratio
            )
            if candidate == track.candidate_state:
                track.candidate_frames += 1
            else:
                track.candidate_state = candidate
                track.candidate_frames = 1
            if candidate != track.pinching and (
                track.candidate_frames >= self._configuration.stable_frames
            ):
                track.pinching = candidate
            track.handedness = detection.handedness
            track.wrist = detection.landmarks[0]
            next_tracks[track.hand_id] = track
            observed_hands.append(
                ObservedHand(
                    hand_id=track.hand_id,
                    handedness=detection.handedness,
                    handedness_score=detection.handedness_score,
                    landmarks=detection.landmarks,
                    pinch_ratio=pinch_ratio,
                    pinching=track.pinching,
                    open_palm=_is_open_palm(detection.landmarks),
                )
            )

        self._tracks = next_tracks
        self._latest = HandObservation(
            source_frame_id=source_frame_id,
            source_captured_at_ns=source_captured_at_ns,
            observed_at_ns=observed_at_ns,
            hands=tuple(observed_hands),
        )
        return self._latest

    def _assign_tracks(
        self, detections: tuple[DetectedHand, ...]
    ) -> list[tuple[DetectedHand, _HandTrack]]:
        available = dict(self._tracks)
        assignments: list[tuple[DetectedHand, _HandTrack]] = []
        for detection in detections:
            compatible = [
                track
                for track in available.values()
                if track.handedness in (detection.handedness, Handedness.UNKNOWN)
                or detection.handedness is Handedness.UNKNOWN
            ]
            nearest = min(
                compatible,
                key=lambda track: _distance(track.wrist, detection.landmarks[0]),
                default=None,
            )
            if nearest is None or (
                _distance(nearest.wrist, detection.landmarks[0])
                > self._configuration.identity_maximum_wrist_distance
            ):
                nearest = _HandTrack(
                    hand_id=HandIdentity(self._next_identity),
                    handedness=detection.handedness,
                    wrist=detection.landmarks[0],
                )
                self._next_identity += 1
            else:
                del available[nearest.hand_id]
            assignments.append((detection, nearest))
        return assignments


class HandObserver(Protocol):
    @property
    def latest(self) -> HandObservation | None: ...

    def submit(self, frame: FramePacket) -> None: ...

    def observation_for(self, frame_id: int) -> HandObservation | None: ...

    @property
    def dropped_frames(self) -> int: ...

    def raise_if_failed(self) -> None: ...

    def close(self) -> None: ...


@dataclass(frozen=True)
class _SubmittedFrame:
    frame_id: int
    captured_at_ns: int


class NullHandObserver:
    @property
    def latest(self) -> HandObservation | None:
        return None

    @property
    def dropped_frames(self) -> int:
        return 0

    def submit(self, frame: FramePacket) -> None:
        del frame

    def observation_for(self, frame_id: int) -> HandObservation | None:
        del frame_id
        return None

    def raise_if_failed(self) -> None:
        pass

    def close(self) -> None:
        pass


class MediaPipeHandObserver:
    """Non-blocking MediaPipe live-stream adapter with application-owned observations."""

    def __init__(
        self,
        landmarker: Any,
        image_factory: Callable[[np.ndarray[Any, Any]], Any],
        *,
        tracker: HandObservationTracker | None = None,
        clock: Callable[[], int] = time.monotonic_ns,
    ) -> None:
        self._landmarker = landmarker
        self._image_factory = image_factory
        self._tracker = tracker or HandObservationTracker()
        self._clock = clock
        self._lock = threading.RLock()
        self._input: LatestValueSlot[FramePacket] = LatestValueSlot()
        self._pending: dict[int, _SubmittedFrame] = {}
        self._next_timestamp_ms = 0
        self._dropped_callbacks = 0
        self._failure: BaseException | None = None
        self._worker = threading.Thread(
            target=self._submit_latest,
            name="hand-observation-submitter",
        )
        self._worker.start()

    @classmethod
    def open(
        cls,
        model_path: Path,
        configuration: HandObservationConfig = HandObservationConfig(),
        *,
        clock: Callable[[], int] = time.monotonic_ns,
    ) -> Self:
        _verify_model_asset(model_path)
        import mediapipe as mp  # type: ignore[import-untyped]

        observer = cls.__new__(cls)
        tracker = HandObservationTracker(configuration)
        options = mp.tasks.vision.HandLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(model_path)),
            running_mode=mp.tasks.vision.RunningMode.LIVE_STREAM,
            num_hands=2,
            result_callback=observer._accept_result,
        )
        landmarker = mp.tasks.vision.HandLandmarker.create_from_options(options)
        cls.__init__(
            observer,
            landmarker,
            lambda rgb: mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb),
            tracker=tracker,
            clock=clock,
        )
        return observer

    @property
    def latest(self) -> HandObservation | None:
        with self._lock:
            return self._tracker.latest

    @property
    def dropped_frames(self) -> int:
        with self._lock:
            return self._input.dropped_values + self._dropped_callbacks

    def submit(self, frame: FramePacket) -> None:
        self._input.publish(frame)

    def observation_for(self, frame_id: int) -> HandObservation | None:
        observation = self.latest
        if observation is not None and observation.source_frame_id == frame_id:
            return observation
        return None

    def _submit_latest(self) -> None:
        try:
            while (frame := self._input.receive()) is not None:
                self._detect_async(frame)
        except BaseException as error:
            with self._lock:
                self._failure = error

    def _detect_async(self, frame: FramePacket) -> None:
        rgb = cv2.cvtColor(frame.bgr, cv2.COLOR_BGR2RGB)
        image = self._image_factory(rgb)
        with self._lock:
            timestamp_ms = max(frame.captured_at_ns // 1_000_000, self._next_timestamp_ms)
            self._next_timestamp_ms = timestamp_ms + 1
            self._pending[timestamp_ms] = _SubmittedFrame(
                frame_id=frame.frame_id,
                captured_at_ns=frame.captured_at_ns,
            )
            while len(self._pending) > 64:
                del self._pending[min(self._pending)]
                self._dropped_callbacks += 1
        self._landmarker.detect_async(image, timestamp_ms)

    def raise_if_failed(self) -> None:
        with self._lock:
            failure = self._failure
        if failure is not None:
            raise RuntimeError("hand observation callback failed") from failure

    def close(self) -> None:
        self._input.close()
        self._worker.join()
        self._landmarker.close()

    def _accept_result(self, result: Any, unused_image: Any, timestamp_ms: int) -> None:
        del unused_image
        try:
            detections = tuple(
                _detected_hand(categories, landmarks)
                for categories, landmarks in zip(
                    result.handedness,
                    result.hand_landmarks,
                    strict=True,
                )
            )
            with self._lock:
                submitted = self._pending.pop(timestamp_ms, None)
                if submitted is None:
                    return
                for older_timestamp in tuple(self._pending):
                    if older_timestamp < timestamp_ms:
                        del self._pending[older_timestamp]
                        self._dropped_callbacks += 1
                self._tracker.observe(
                    source_frame_id=submitted.frame_id,
                    source_captured_at_ns=submitted.captured_at_ns,
                    observed_at_ns=self._clock(),
                    detections=detections,
                )
        except BaseException as error:
            with self._lock:
                self._failure = error


def _detected_hand(categories: list[Any], landmarks: list[Any]) -> DetectedHand:
    primary = categories[0] if categories else None
    label = str(getattr(primary, "category_name", "")).lower()
    handedness = {
        "left": Handedness.LEFT,
        "right": Handedness.RIGHT,
    }.get(label, Handedness.UNKNOWN)
    return DetectedHand(
        handedness=handedness,
        handedness_score=float(getattr(primary, "score", 0.0)),
        landmarks=tuple(
            NormalizedLandmark(float(point.x), float(point.y), float(point.z))
            for point in landmarks
        ),
    )


def _verify_model_asset(model_path: Path) -> None:
    from magicians_eraser.assets import DEFAULT_MANIFEST, asset_sha256, load_backend

    corrective_command = ".venv/bin/python scripts/setup_models.py --backend edgetam"
    if not model_path.is_file():
        raise RuntimeError(
            f"Hand Landmarker asset not found: {model_path}; run {corrective_command}"
        )
    backend = load_backend(DEFAULT_MANIFEST, "edgetam")
    specification = next(
        asset for asset in backend.assets if asset.relative_path.name == "hand_landmarker.task"
    )
    if (
        model_path.stat().st_size != specification.size_bytes
        or asset_sha256(model_path) != specification.sha256
    ):
        raise RuntimeError(
            f"Hand Landmarker asset checksum is invalid: {model_path}; run "
            f"{corrective_command} --repair"
        )


def _pinch_ratio(landmarks: tuple[NormalizedLandmark, ...]) -> float:
    palm_scale = _distance(landmarks[0], landmarks[9])
    if palm_scale <= 1e-6:
        return math.inf
    return _distance(landmarks[4], landmarks[8]) / palm_scale


def _is_open_palm(landmarks: tuple[NormalizedLandmark, ...]) -> bool:
    wrist = landmarks[0]
    return all(
        _distance(wrist, landmarks[tip]) > _distance(wrist, landmarks[pip]) * 1.35
        for tip, pip in ((8, 6), (12, 10), (16, 14), (20, 18))
    )


def _distance(first: NormalizedLandmark, second: NormalizedLandmark) -> float:
    return math.hypot(first.x - second.x, first.y - second.y)
