from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum

import cv2
import numpy as np
from numpy.typing import NDArray

from magicians_eraser.hand_observation import (
    INDEX_FINGER_TIP_LANDMARK_INDEX,
    HandIdentity,
    HandObservation,
    ObservedHand,
)


class LassoPhase(Enum):
    IDLE = "idle"
    DRAWING = "drawing"


class LassoRejectionReason(Enum):
    TOO_BRIEF = "too-brief"
    TOO_SHORT = "too-short"
    TOO_SMALL = "too-small"
    INVALID_GEOMETRY = "invalid-geometry"


class LassoCancellationReason(Enum):
    CONTROLLING_HAND_LOST = "controlling-hand-lost"
    ESCAPE = "escape"
    RESET = "reset"


@dataclass(frozen=True)
class NormalizedPoint:
    x: float
    y: float

    def to_pixel(self, resolution: tuple[int, int]) -> tuple[int, int]:
        width, height = resolution
        if width <= 0 or height <= 0:
            raise ValueError("point projection resolution must be positive")
        return (
            min(width - 1, max(0, round(self.x * (width - 1)))),
            min(height - 1, max(0, round(self.y * (height - 1)))),
        )


@dataclass(frozen=True)
class LassoConfig:
    sample_distance: float = 0.012
    minimum_duration_ms: float = 250.0
    minimum_path_length: float = 0.20
    minimum_area: float = 0.002

    def __post_init__(self) -> None:
        if self.sample_distance <= 0:
            raise ValueError("Lasso sample distance must be positive")
        if self.minimum_duration_ms <= 0:
            raise ValueError("Lasso minimum duration must be positive")
        if self.minimum_path_length <= 0:
            raise ValueError("Lasso minimum path length must be positive")
        if not 0 < self.minimum_area < 1:
            raise ValueError("Lasso minimum area must be between zero and one")


@dataclass(frozen=True, eq=False)
class LassoCandidate:
    controlling_hand: HandIdentity
    started_frame_id: int
    started_at_ns: int
    completed_frame_id: int
    completed_at_ns: int
    points: tuple[NormalizedPoint, ...]
    mask: NDArray[np.bool_]

    def __post_init__(self) -> None:
        owned_mask = self.mask.copy()
        owned_mask.setflags(write=False)
        object.__setattr__(self, "mask", owned_mask)


@dataclass(frozen=True)
class LassoGeometry:
    duration_ms: float
    path_length: float
    area: float
    geometrically_valid: bool


@dataclass(frozen=True)
class LassoStarted:
    controlling_hand: HandIdentity
    source_frame_id: int
    started_at_ns: int


@dataclass(frozen=True)
class LassoCompleted:
    candidate: LassoCandidate


@dataclass(frozen=True)
class LassoRejected:
    controlling_hand: HandIdentity
    reason: LassoRejectionReason
    rejected_frame_id: int
    rejected_at_ns: int


@dataclass(frozen=True)
class LassoCancelled:
    controlling_hand: HandIdentity
    reason: LassoCancellationReason
    cancelled_at_ns: int


LassoEvent = LassoStarted | LassoCompleted | LassoRejected | LassoCancelled


@dataclass(frozen=True)
class LassoView:
    phase: LassoPhase
    configuration: LassoConfig
    controlling_hand: HandIdentity | None
    sampled_points: tuple[NormalizedPoint, ...]
    rejection_reason: LassoRejectionReason | None = None
    cancellation_reason: LassoCancellationReason | None = None
    geometry: LassoGeometry | None = None

    @property
    def presentation_message(self) -> str | None:
        if self.rejection_reason is None:
            return None
        return "Lasso rejected — Retry with a slower, wider trace"


class LassoController:
    """Owns one Controlling Hand's distance-resampled Lasso interaction."""

    def __init__(
        self,
        configuration: LassoConfig = LassoConfig(),
        *,
        canonical_resolution: tuple[int, int] = (1280, 720),
    ) -> None:
        self._configuration = configuration
        self._width, self._height = canonical_resolution
        if self._width <= 0 or self._height <= 0:
            raise ValueError("canonical Lasso resolution must be positive")
        self._controlling_hand: HandIdentity | None = None
        self._started_frame_id: int | None = None
        self._started_at_ns: int | None = None
        self._sampled_points: list[NormalizedPoint] = []
        self._raw_points: list[NormalizedPoint] = []
        self._last_input_point: NormalizedPoint | None = None
        self._distance_to_next_sample = configuration.sample_distance
        self._events: list[LassoEvent] = []
        self._rejection_reason: LassoRejectionReason | None = None
        self._cancellation_reason: LassoCancellationReason | None = None
        self._geometry: LassoGeometry | None = None
        self._awaiting_pinch_release = False

    @property
    def view(self) -> LassoView:
        return LassoView(
            phase=(LassoPhase.DRAWING if self._controlling_hand is not None else LassoPhase.IDLE),
            configuration=self._configuration,
            controlling_hand=self._controlling_hand,
            sampled_points=tuple(self._sampled_points),
            rejection_reason=self._rejection_reason,
            cancellation_reason=self._cancellation_reason,
            geometry=self._geometry,
        )

    @property
    def events(self) -> tuple[LassoEvent, ...]:
        return tuple(self._events)

    def observe(self, observation: HandObservation) -> None:
        if self._controlling_hand is None:
            if self._awaiting_pinch_release:
                if not any(hand.pinching for hand in observation.hands):
                    self._awaiting_pinch_release = False
                return
            starter = next((hand for hand in observation.hands if hand.pinching), None)
            if starter is not None:
                self._start(starter, observation)
            return

        owner = next(
            (hand for hand in observation.hands if hand.hand_id == self._controlling_hand),
            None,
        )
        if owner is None:
            self.cancel(
                LassoCancellationReason.CONTROLLING_HAND_LOST,
                cancelled_at_ns=observation.source_captured_at_ns,
            )
            return
        point = _index_tip(owner)
        if owner.pinching:
            self._append_resampled(point)
            assert self._started_at_ns is not None
            self._geometry = _measure_validated_geometry(
                sampled_points=tuple(self._sampled_points),
                raw_points=tuple(self._raw_points),
                started_at_ns=self._started_at_ns,
                finished_at_ns=observation.source_captured_at_ns,
            )
            return
        self._append_final(point)
        self._complete(observation)

    def cancel(self, reason: LassoCancellationReason, *, cancelled_at_ns: int) -> bool:
        if self._controlling_hand is None:
            return False
        self._events.append(LassoCancelled(self._controlling_hand, reason, cancelled_at_ns))
        self._cancellation_reason = reason
        self._awaiting_pinch_release = True
        self._discard()
        return True

    def _start(self, hand: ObservedHand, observation: HandObservation) -> None:
        self._controlling_hand = hand.hand_id
        self._started_frame_id = observation.source_frame_id
        self._started_at_ns = observation.source_captured_at_ns
        self._sampled_points = [_index_tip(hand)]
        self._raw_points = [self._sampled_points[0]]
        self._last_input_point = self._sampled_points[0]
        self._distance_to_next_sample = self._configuration.sample_distance
        self._rejection_reason = None
        self._cancellation_reason = None
        self._geometry = LassoGeometry(0.0, 0.0, 0.0, False)
        self._events.append(
            LassoStarted(
                hand.hand_id,
                observation.source_frame_id,
                observation.source_captured_at_ns,
            )
        )

    def _append_resampled(self, point: NormalizedPoint) -> None:
        assert self._last_input_point is not None
        if _distance(self._raw_points[-1], point) > 1e-9:
            self._raw_points.append(point)
        start = self._last_input_point
        distance = _distance(start, point)
        while distance + 1e-12 >= self._distance_to_next_sample:
            fraction = self._distance_to_next_sample / distance
            start = NormalizedPoint(
                start.x + (point.x - start.x) * fraction,
                start.y + (point.y - start.y) * fraction,
            )
            self._sampled_points.append(start)
            distance = _distance(start, point)
            self._distance_to_next_sample = self._configuration.sample_distance
            if distance <= 1e-12:
                break
        self._distance_to_next_sample -= distance
        self._last_input_point = point

    def _append_final(self, point: NormalizedPoint) -> None:
        self._append_resampled(point)
        if _distance(self._sampled_points[-1], point) > 1e-9:
            self._sampled_points.append(point)

    def _complete(self, observation: HandObservation) -> None:
        assert self._controlling_hand is not None
        assert self._started_frame_id is not None
        assert self._started_at_ns is not None
        points = _close_points(tuple(self._sampled_points))
        geometry = _measure_validated_geometry(
            sampled_points=tuple(self._sampled_points),
            raw_points=tuple(self._raw_points),
            started_at_ns=self._started_at_ns,
            finished_at_ns=observation.source_captured_at_ns,
        )
        self._geometry = geometry
        rejection_reason: LassoRejectionReason | None = None
        if geometry.duration_ms < self._configuration.minimum_duration_ms:
            rejection_reason = LassoRejectionReason.TOO_BRIEF
        elif geometry.path_length < self._configuration.minimum_path_length:
            rejection_reason = LassoRejectionReason.TOO_SHORT
        elif not geometry.geometrically_valid:
            rejection_reason = LassoRejectionReason.INVALID_GEOMETRY
        elif geometry.area < self._configuration.minimum_area:
            rejection_reason = LassoRejectionReason.TOO_SMALL
        if rejection_reason is None:
            mask = np.zeros((self._height, self._width), dtype=np.uint8)
            polygon = np.array(
                [point.to_pixel((self._width, self._height)) for point in points[:-1]],
                dtype=np.int32,
            )
            cv2.fillPoly(mask, (polygon,), 1)
            self._events.append(
                LassoCompleted(
                    LassoCandidate(
                        controlling_hand=self._controlling_hand,
                        started_frame_id=self._started_frame_id,
                        started_at_ns=self._started_at_ns,
                        completed_frame_id=observation.source_frame_id,
                        completed_at_ns=observation.source_captured_at_ns,
                        points=points,
                        mask=mask.astype(np.bool_),
                    )
                )
            )
        else:
            self._rejection_reason = rejection_reason
            self._events.append(
                LassoRejected(
                    controlling_hand=self._controlling_hand,
                    reason=rejection_reason,
                    rejected_frame_id=observation.source_frame_id,
                    rejected_at_ns=observation.source_captured_at_ns,
                )
            )
        self._discard()

    def _discard(self) -> None:
        self._controlling_hand = None
        self._started_frame_id = None
        self._started_at_ns = None
        self._sampled_points.clear()
        self._raw_points.clear()
        self._last_input_point = None
        self._distance_to_next_sample = self._configuration.sample_distance


def _index_tip(hand: ObservedHand) -> NormalizedPoint:
    landmark = hand.landmarks[INDEX_FINGER_TIP_LANDMARK_INDEX]
    return NormalizedPoint(
        min(1.0, max(0.0, landmark.x)),
        min(1.0, max(0.0, landmark.y)),
    )


def _distance(first: NormalizedPoint, second: NormalizedPoint) -> float:
    return math.hypot(second.x - first.x, second.y - first.y)


def _measure_geometry(
    points: tuple[NormalizedPoint, ...],
    *,
    started_at_ns: int,
    finished_at_ns: int,
) -> LassoGeometry:
    closed_points = _close_points(points)
    path_length = sum(
        _distance(start, finish) for start, finish in zip(closed_points, closed_points[1:])
    )
    area = (
        abs(
            sum(
                start.x * finish.y - finish.x * start.y
                for start, finish in zip(closed_points, closed_points[1:])
            )
        )
        / 2.0
    )
    return LassoGeometry(
        duration_ms=(finished_at_ns - started_at_ns) / 1_000_000,
        path_length=path_length,
        area=area,
        geometrically_valid=(len(points) >= 3 and not _has_self_intersection(closed_points)),
    )


def _measure_validated_geometry(
    *,
    sampled_points: tuple[NormalizedPoint, ...],
    raw_points: tuple[NormalizedPoint, ...],
    started_at_ns: int,
    finished_at_ns: int,
) -> LassoGeometry:
    sampled = _measure_geometry(
        sampled_points,
        started_at_ns=started_at_ns,
        finished_at_ns=finished_at_ns,
    )
    raw = _measure_geometry(
        raw_points,
        started_at_ns=started_at_ns,
        finished_at_ns=finished_at_ns,
    )
    return LassoGeometry(
        duration_ms=sampled.duration_ms,
        path_length=sampled.path_length,
        area=sampled.area,
        geometrically_valid=(sampled.geometrically_valid and raw.geometrically_valid),
    )


def _close_points(points: tuple[NormalizedPoint, ...]) -> tuple[NormalizedPoint, ...]:
    if not points or _distance(points[-1], points[0]) <= 1e-9:
        return points
    return tuple((*points, points[0]))


def _has_self_intersection(points: tuple[NormalizedPoint, ...]) -> bool:
    segment_count = len(points) - 1
    for first_index in range(segment_count):
        first_start = points[first_index]
        first_finish = points[first_index + 1]
        for second_index in range(first_index + 2, segment_count):
            if first_index == 0 and second_index == segment_count - 1:
                continue
            if _segments_intersect(
                first_start,
                first_finish,
                points[second_index],
                points[second_index + 1],
            ):
                return True
    return False


def _segments_intersect(
    first_start: NormalizedPoint,
    first_finish: NormalizedPoint,
    second_start: NormalizedPoint,
    second_finish: NormalizedPoint,
) -> bool:
    first_side = _cross(first_start, first_finish, second_start)
    second_side = _cross(first_start, first_finish, second_finish)
    third_side = _cross(second_start, second_finish, first_start)
    fourth_side = _cross(second_start, second_finish, first_finish)
    if first_side * second_side < -1e-12 and third_side * fourth_side < -1e-12:
        return True
    return (
        (abs(first_side) <= 1e-12 and _on_segment(first_start, first_finish, second_start))
        or (abs(second_side) <= 1e-12 and _on_segment(first_start, first_finish, second_finish))
        or (abs(third_side) <= 1e-12 and _on_segment(second_start, second_finish, first_start))
        or (abs(fourth_side) <= 1e-12 and _on_segment(second_start, second_finish, first_finish))
    )


def _on_segment(
    start: NormalizedPoint,
    finish: NormalizedPoint,
    point: NormalizedPoint,
) -> bool:
    return (
        min(start.x, finish.x) - 1e-12 <= point.x <= max(start.x, finish.x) + 1e-12
        and min(start.y, finish.y) - 1e-12 <= point.y <= max(start.y, finish.y) + 1e-12
    )


def _cross(start: NormalizedPoint, finish: NormalizedPoint, point: NormalizedPoint) -> float:
    return (finish.x - start.x) * (point.y - start.y) - (finish.y - start.y) * (point.x - start.x)
