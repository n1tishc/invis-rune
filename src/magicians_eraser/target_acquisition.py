from __future__ import annotations

import threading
from dataclasses import dataclass
from enum import Enum
from typing import Protocol

import cv2
import numpy as np
from numpy.typing import NDArray

from magicians_eraser.hand_observation import HandObservation
from magicians_eraser.lasso import LassoCandidate, NormalizedPoint
from magicians_eraser.live_io import LatestValueSlot
from magicians_eraser.temporal import (
    FramePacket,
    MaskCandidate,
    TargetPrompt,
    TemporalSegmenter,
    owned_binary_mask,
)


class MaskRejectionReason(Enum):
    EMPTY = "empty"
    OUTSIDE_LASSO = "outside-lasso"
    AREA_IMPLAUSIBLE = "area-implausible"
    FRAME_EDGE_CONTACT = "frame-edge-contact"
    FRAGMENTED = "fragmented"
    HAND_OVERLAP = "hand-overlap"
    UNSTABLE = "unstable"
    TARGET_MOVED = "target-moved"


class TargetAcquisitionPhase(Enum):
    IDLE = "idle"
    EVALUATING = "evaluating"
    ACCEPTED = "accepted"
    REJECTED = "rejected"


@dataclass(frozen=True)
class TargetAcquisitionConfig:
    positive_point_count: int = 3
    negative_point_count: int = 12
    stability_frame_count: int = 3
    minimum_lasso_containment: float = 0.90
    minimum_relative_area: float = 0.03
    maximum_relative_area: float = 1.0
    maximum_frame_edge_contact: float = 0.0
    maximum_components: int = 2
    minimum_largest_component: float = 0.95
    maximum_hand_overlap: float = 0.15
    minimum_stability_iou: float = 0.85
    maximum_centroid_shift: float = 0.03
    hand_mask_padding_pixels: int = 8

    def __post_init__(self) -> None:
        if self.positive_point_count < 1:
            raise ValueError("Target acquisition needs at least one positive point")
        if self.negative_point_count < 1:
            raise ValueError("Target acquisition needs at least one negative point")
        if self.stability_frame_count < 2:
            raise ValueError("Target acquisition stability needs at least two frames")
        for name, value in (
            ("minimum Lasso containment", self.minimum_lasso_containment),
            ("minimum relative area", self.minimum_relative_area),
            ("maximum relative area", self.maximum_relative_area),
            ("maximum frame-edge contact", self.maximum_frame_edge_contact),
            ("minimum largest component", self.minimum_largest_component),
            ("maximum hand overlap", self.maximum_hand_overlap),
            ("minimum stability IoU", self.minimum_stability_iou),
            ("maximum centroid shift", self.maximum_centroid_shift),
        ):
            if not 0 <= value <= 1:
                raise ValueError(f"Target acquisition {name} must be between zero and one")
        if self.minimum_relative_area <= 0:
            raise ValueError("Target acquisition minimum relative area must be positive")
        if self.maximum_relative_area < self.minimum_relative_area:
            raise ValueError("maximum relative area must not be below its minimum")
        if self.maximum_components < 1:
            raise ValueError("Target acquisition component limit must be positive")
        if self.hand_mask_padding_pixels < 0:
            raise ValueError("Target acquisition hand-mask padding must not be negative")


@dataclass(frozen=True)
class AcquisitionPrompt:
    segmenter_prompt: TargetPrompt
    allowed_region: NDArray[np.bool_]


@dataclass(frozen=True, eq=False)
class CandidateValidation:
    mask: NDArray[np.bool_]
    rejection_reasons: tuple[MaskRejectionReason, ...]
    lasso_containment: float
    relative_area: float
    frame_edge_contact: float
    component_count: int
    largest_component_fraction: float
    hand_overlap: float
    backend_score: float | None

    @property
    def accepted(self) -> bool:
        return not self.rejection_reasons


@dataclass(frozen=True)
class StabilityEvidence:
    frame_count: int
    minimum_iou: float
    maximum_centroid_shift: float
    rejection_reasons: tuple[MaskRejectionReason, ...]

    @property
    def accepted(self) -> bool:
        return not self.rejection_reasons


@dataclass(frozen=True)
class TargetAcquisitionInput:
    frame: FramePacket
    mask: NDArray[np.bool_]
    prompt: AcquisitionPrompt
    lasso: LassoCandidate
    stability: StabilityEvidence


@dataclass(frozen=True)
class TargetMaskEvaluationStarted:
    lasso: LassoCandidate


@dataclass(frozen=True)
class TargetMaskAccepted:
    acquisition: TargetAcquisitionInput


@dataclass(frozen=True)
class TargetMaskRejected:
    frame_id: int
    captured_at_ns: int
    reasons: tuple[MaskRejectionReason, ...]


TargetAcquisitionEvent = TargetMaskEvaluationStarted | TargetMaskAccepted | TargetMaskRejected


@dataclass(frozen=True)
class TargetAcquisitionView:
    phase: TargetAcquisitionPhase
    configuration: TargetAcquisitionConfig
    prompt: AcquisitionPrompt | None
    candidate_mask: NDArray[np.bool_] | None
    accepted_mask: NDArray[np.bool_] | None
    stability: StabilityEvidence | None
    rejection_reasons: tuple[MaskRejectionReason, ...]
    evaluated_frames: int
    dropped_frames: int

    @property
    def presentation_message(self) -> str | None:
        messages = {
            TargetAcquisitionPhase.EVALUATING: "Hold the Target still — evaluating mask",
            TargetAcquisitionPhase.ACCEPTED: "Target acquired",
            TargetAcquisitionPhase.REJECTED: "Try the lasso again",
        }
        return messages.get(self.phase)

    @property
    def allows_lasso(self) -> bool:
        return self.phase in (TargetAcquisitionPhase.IDLE, TargetAcquisitionPhase.REJECTED)


@dataclass(frozen=True)
class _AcquisitionFrame:
    generation: int
    frame: FramePacket
    visible_hand_mask: NDArray[np.bool_]


class TargetAcquirer(Protocol):
    @property
    def view(self) -> TargetAcquisitionView: ...

    @property
    def events(self) -> tuple[TargetAcquisitionEvent, ...]: ...

    def begin(self, lasso: LassoCandidate) -> bool: ...

    def submit(
        self,
        frame: FramePacket,
        visible_hand_mask: NDArray[np.bool_],
    ) -> bool: ...

    def reset(self) -> None: ...

    def raise_if_failed(self) -> None: ...

    def close(self) -> None: ...


class NullTargetMaskAcquisition:
    def __init__(
        self,
        configuration: TargetAcquisitionConfig = TargetAcquisitionConfig(),
    ) -> None:
        self._view = TargetAcquisitionView(
            phase=TargetAcquisitionPhase.IDLE,
            configuration=configuration,
            prompt=None,
            candidate_mask=None,
            accepted_mask=None,
            stability=None,
            rejection_reasons=(),
            evaluated_frames=0,
            dropped_frames=0,
        )

    @property
    def view(self) -> TargetAcquisitionView:
        return self._view

    @property
    def events(self) -> tuple[TargetAcquisitionEvent, ...]:
        return ()

    def begin(self, lasso: LassoCandidate) -> bool:
        del lasso
        return False

    def submit(
        self,
        frame: FramePacket,
        visible_hand_mask: NDArray[np.bool_],
    ) -> bool:
        del frame, visible_hand_mask
        return False

    def reset(self) -> None:
        pass

    def raise_if_failed(self) -> None:
        pass

    def close(self) -> None:
        pass


class TargetMaskAcquisition:
    """Evaluates latest stationary frames through the temporal-segmenter proposal boundary."""

    def __init__(
        self,
        segmenter: TemporalSegmenter,
        configuration: TargetAcquisitionConfig = TargetAcquisitionConfig(),
    ) -> None:
        self._segmenter = segmenter
        self._configuration = configuration
        self._input: LatestValueSlot[_AcquisitionFrame] = LatestValueSlot()
        self._lock = threading.Lock()
        self._phase = TargetAcquisitionPhase.IDLE
        self._generation = 0
        self._prompt: AcquisitionPrompt | None = None
        self._lasso: LassoCandidate | None = None
        self._validations: list[CandidateValidation] = []
        self._candidate_mask: NDArray[np.bool_] | None = None
        self._accepted_mask: NDArray[np.bool_] | None = None
        self._stability: StabilityEvidence | None = None
        self._rejection_reasons: tuple[MaskRejectionReason, ...] = ()
        self._events: list[TargetAcquisitionEvent] = []
        self._failure: BaseException | None = None
        self._closed = False
        self._worker = threading.Thread(
            target=self._evaluate_latest,
            name="target-mask-acquisition",
        )
        self._worker.start()

    @property
    def view(self) -> TargetAcquisitionView:
        with self._lock:
            return TargetAcquisitionView(
                phase=self._phase,
                configuration=self._configuration,
                prompt=self._prompt,
                candidate_mask=self._candidate_mask,
                accepted_mask=self._accepted_mask,
                stability=self._stability,
                rejection_reasons=self._rejection_reasons,
                evaluated_frames=len(self._validations),
                dropped_frames=self._input.dropped_values,
            )

    @property
    def events(self) -> tuple[TargetAcquisitionEvent, ...]:
        with self._lock:
            return tuple(self._events)

    def begin(self, lasso: LassoCandidate) -> bool:
        prompt = build_acquisition_prompt(lasso, self._configuration)
        with self._lock:
            if self._phase not in (
                TargetAcquisitionPhase.IDLE,
                TargetAcquisitionPhase.REJECTED,
            ):
                return False
            self._generation += 1
            self._phase = TargetAcquisitionPhase.EVALUATING
            self._prompt = prompt
            self._lasso = lasso
            self._clear_attempt_state()
            self._events.append(TargetMaskEvaluationStarted(lasso))
            return True

    def submit(
        self,
        frame: FramePacket,
        visible_hand_mask: NDArray[np.bool_],
    ) -> bool:
        shape = (frame.bgr.shape[0], frame.bgr.shape[1])
        hands = owned_binary_mask(visible_hand_mask, shape)
        with self._lock:
            if self._phase is not TargetAcquisitionPhase.EVALUATING:
                return False
            generation = self._generation
        self._input.publish(_AcquisitionFrame(generation, frame, hands))
        return True

    def reset(self) -> None:
        with self._lock:
            self._generation += 1
            self._phase = TargetAcquisitionPhase.IDLE
            self._prompt = None
            self._lasso = None
            self._clear_attempt_state()

    def raise_if_failed(self) -> None:
        with self._lock:
            failure = self._failure
        if failure is not None:
            raise RuntimeError("Target mask acquisition failed") from failure

    def close(self) -> None:
        if self._closed:
            return
        self._input.close()
        self._worker.join()
        self._segmenter.close()
        self._closed = True
        self.raise_if_failed()

    def _evaluate_latest(self) -> None:
        try:
            while (sample := self._input.receive()) is not None:
                self._evaluate(sample)
        except BaseException as error:
            with self._lock:
                self._failure = error

    def _evaluate(self, sample: _AcquisitionFrame) -> None:
        with self._lock:
            if (
                sample.generation != self._generation
                or self._phase is not TargetAcquisitionPhase.EVALUATING
                or self._prompt is None
                or self._lasso is None
            ):
                return
            prompt = self._prompt
            lasso = self._lasso
            reference = self._validations[0].mask if self._validations else None

        candidates = self._segmenter.propose(sample.frame, prompt.segmenter_prompt)
        validations = tuple(
            validate_mask_candidate(
                candidate,
                prompt,
                sample.visible_hand_mask,
                self._configuration,
            )
            for candidate in candidates
        )
        selected = _select_validation(validations, reference)
        with self._lock:
            if sample.generation != self._generation:
                return
            if selected is not None:
                self._candidate_mask = selected.mask
            if selected is None or not selected.accepted:
                reasons = _candidate_rejection_reasons(validations)
                self._reject(sample.frame, reasons)
                return
            self._candidate_mask = selected.mask
            self._validations.append(selected)
            if len(self._validations) < self._configuration.stability_frame_count:
                return
            stability = evaluate_mask_stability(
                tuple(self._validations),
                self._configuration,
            )
            self._stability = stability
            if not stability.accepted:
                self._reject(sample.frame, stability.rejection_reasons)
                return
            self._phase = TargetAcquisitionPhase.ACCEPTED
            self._accepted_mask = selected.mask
            self._events.append(
                TargetMaskAccepted(
                    TargetAcquisitionInput(
                        frame=sample.frame,
                        mask=selected.mask,
                        prompt=prompt,
                        lasso=lasso,
                        stability=stability,
                    )
                )
            )

    def _reject(
        self,
        frame: FramePacket,
        reasons: tuple[MaskRejectionReason, ...],
    ) -> None:
        self._phase = TargetAcquisitionPhase.REJECTED
        self._rejection_reasons = reasons
        self._events.append(
            TargetMaskRejected(
                frame_id=frame.frame_id,
                captured_at_ns=frame.captured_at_ns,
                reasons=reasons,
            )
        )

    def _clear_attempt_state(self) -> None:
        self._validations.clear()
        self._candidate_mask = None
        self._accepted_mask = None
        self._stability = None
        self._rejection_reasons = ()


def _select_validation(
    validations: tuple[CandidateValidation, ...],
    reference: NDArray[np.bool_] | None,
) -> CandidateValidation | None:
    if not validations:
        return None
    accepted = tuple(validation for validation in validations if validation.accepted)
    pool = accepted or validations
    if reference is not None and accepted:
        return max(accepted, key=lambda validation: _mask_iou(reference, validation.mask))
    return max(
        pool,
        key=lambda validation: (
            validation.backend_score if validation.backend_score is not None else -1.0
        ),
    )


def _candidate_rejection_reasons(
    validations: tuple[CandidateValidation, ...],
) -> tuple[MaskRejectionReason, ...]:
    if not validations:
        return (MaskRejectionReason.EMPTY,)
    return tuple(
        dict.fromkeys(
            reason for validation in validations for reason in validation.rejection_reasons
        )
    )


def build_acquisition_prompt(
    lasso: LassoCandidate,
    configuration: TargetAcquisitionConfig = TargetAcquisitionConfig(),
) -> AcquisitionPrompt:
    if lasso.mask.ndim != 2:
        raise ValueError("Lasso allowed region must be a two-dimensional mask")
    allowed_region = owned_binary_mask(
        lasso.mask,
        (lasso.mask.shape[0], lasso.mask.shape[1]),
    )
    foreground_y, foreground_x = np.nonzero(allowed_region)
    if foreground_x.size == 0:
        raise ValueError("Lasso allowed region must not be empty")

    positive_yx = _deep_interior_points(allowed_region, configuration.positive_point_count)
    negative_yx = _outside_boundary_points(allowed_region, configuration.negative_point_count)
    points_yx = np.vstack((positive_yx, negative_yx))
    points_xy = np.ascontiguousarray(points_yx[:, ::-1], dtype=np.float32)
    labels = np.concatenate(
        (
            np.ones(len(positive_yx), dtype=np.int8),
            np.zeros(len(negative_yx), dtype=np.int8),
        )
    )
    box = np.array(
        [
            float(foreground_x.min()),
            float(foreground_y.min()),
            float(foreground_x.max()),
            float(foreground_y.max()),
        ],
        dtype=np.float32,
    )
    return AcquisitionPrompt(
        segmenter_prompt=TargetPrompt(points_xy, labels, box),
        allowed_region=allowed_region,
    )


def visible_hand_mask(
    observation: HandObservation | None,
    shape: tuple[int, int],
    configuration: TargetAcquisitionConfig = TargetAcquisitionConfig(),
) -> NDArray[np.bool_]:
    height, width = shape
    mask: NDArray[np.uint8] = np.zeros(shape, dtype=np.uint8)
    if observation is not None:
        for hand in observation.hands:
            points = np.array(
                [
                    NormalizedPoint(landmark.x, landmark.y).to_pixel((width, height))
                    for landmark in hand.landmarks
                ],
                dtype=np.int32,
            )
            cv2.fillConvexPoly(mask, cv2.convexHull(points), 1)
    if configuration.hand_mask_padding_pixels:
        padding = configuration.hand_mask_padding_pixels
        kernel_size = padding * 2 + 1
        mask = np.asarray(
            cv2.dilate(
                mask,
                np.ones((kernel_size, kernel_size), dtype=np.uint8),
                iterations=1,
            ),
            dtype=np.uint8,
        )
    return owned_binary_mask(mask, shape)


def validate_mask_candidate(
    candidate: MaskCandidate,
    prompt: AcquisitionPrompt,
    visible_hand_mask: NDArray[np.bool_],
    configuration: TargetAcquisitionConfig = TargetAcquisitionConfig(),
) -> CandidateValidation:
    shape = (prompt.allowed_region.shape[0], prompt.allowed_region.shape[1])
    mask = owned_binary_mask(candidate.mask, shape)
    hands = owned_binary_mask(visible_hand_mask, shape)
    area = int(np.count_nonzero(mask))
    allowed_area = int(np.count_nonzero(prompt.allowed_region))
    if area == 0:
        return CandidateValidation(
            mask=mask,
            rejection_reasons=(MaskRejectionReason.EMPTY,),
            lasso_containment=0.0,
            relative_area=0.0,
            frame_edge_contact=0.0,
            component_count=0,
            largest_component_fraction=0.0,
            hand_overlap=0.0,
            backend_score=candidate.backend_score,
        )

    containment = float(np.count_nonzero(mask & prompt.allowed_region) / area)
    relative_area = float(area / allowed_area)
    edge_pixels = int(
        np.count_nonzero(mask[0, :])
        + np.count_nonzero(mask[-1, :])
        + np.count_nonzero(mask[1:-1, 0])
        + np.count_nonzero(mask[1:-1, -1])
    )
    edge_contact = float(edge_pixels / area)
    component_count, labels = cv2.connectedComponents(mask.astype(np.uint8), connectivity=8)
    foreground_components = component_count - 1
    component_areas = np.bincount(labels.ravel())[1:]
    largest_component = float(component_areas.max() / area) if component_areas.size else 0.0
    hand_overlap = float(np.count_nonzero(mask & hands) / area)
    reasons: list[MaskRejectionReason] = []
    if containment < configuration.minimum_lasso_containment:
        reasons.append(MaskRejectionReason.OUTSIDE_LASSO)
    if not (
        configuration.minimum_relative_area <= relative_area <= configuration.maximum_relative_area
    ):
        reasons.append(MaskRejectionReason.AREA_IMPLAUSIBLE)
    if edge_contact > configuration.maximum_frame_edge_contact:
        reasons.append(MaskRejectionReason.FRAME_EDGE_CONTACT)
    if (
        foreground_components > configuration.maximum_components
        or largest_component < configuration.minimum_largest_component
    ):
        reasons.append(MaskRejectionReason.FRAGMENTED)
    if hand_overlap > configuration.maximum_hand_overlap:
        reasons.append(MaskRejectionReason.HAND_OVERLAP)
    return CandidateValidation(
        mask=mask,
        rejection_reasons=tuple(reasons),
        lasso_containment=containment,
        relative_area=relative_area,
        frame_edge_contact=edge_contact,
        component_count=foreground_components,
        largest_component_fraction=largest_component,
        hand_overlap=hand_overlap,
        backend_score=candidate.backend_score,
    )


def evaluate_mask_stability(
    validations: tuple[CandidateValidation, ...],
    configuration: TargetAcquisitionConfig = TargetAcquisitionConfig(),
) -> StabilityEvidence:
    reasons = list(
        dict.fromkeys(
            reason for validation in validations for reason in validation.rejection_reasons
        )
    )
    if len(validations) != configuration.stability_frame_count:
        reasons.append(MaskRejectionReason.UNSTABLE)
    minimum_iou = 0.0
    maximum_shift = 0.0
    if validations:
        reference = validations[0].mask
        ious = [_mask_iou(reference, validation.mask) for validation in validations[1:]]
        shifts = [_centroid_shift(reference, validation.mask) for validation in validations[1:]]
        minimum_iou = min(ious, default=1.0)
        maximum_shift = max(shifts, default=0.0)
        if minimum_iou < configuration.minimum_stability_iou:
            reasons.append(MaskRejectionReason.UNSTABLE)
        if maximum_shift > configuration.maximum_centroid_shift:
            reasons.append(MaskRejectionReason.TARGET_MOVED)
    return StabilityEvidence(
        frame_count=len(validations),
        minimum_iou=minimum_iou,
        maximum_centroid_shift=maximum_shift,
        rejection_reasons=tuple(dict.fromkeys(reasons)),
    )


def _mask_iou(first: NDArray[np.bool_], second: NDArray[np.bool_]) -> float:
    union = int(np.count_nonzero(first | second))
    if union == 0:
        return 0.0
    return float(np.count_nonzero(first & second) / union)


def _centroid_shift(first: NDArray[np.bool_], second: NDArray[np.bool_]) -> float:
    first_points = np.argwhere(first)
    second_points = np.argwhere(second)
    if not len(first_points) or not len(second_points):
        return 1.0
    shift = float(np.linalg.norm(first_points.mean(axis=0) - second_points.mean(axis=0)))
    height, width = first.shape
    return shift / float(np.hypot(height, width))


def _deep_interior_points(
    allowed_region: NDArray[np.bool_],
    count: int,
) -> NDArray[np.int32]:
    distances = cv2.distanceTransform(allowed_region.astype(np.uint8), cv2.DIST_L2, 5)
    candidates = np.argwhere(allowed_region)
    scores = distances[candidates[:, 0], candidates[:, 1]]
    ordered = candidates[np.argsort(-scores, kind="stable")]
    return _select_spaced(ordered, count)


def _outside_boundary_points(
    allowed_region: NDArray[np.bool_],
    count: int,
) -> NDArray[np.int32]:
    expanded = cv2.dilate(
        allowed_region.astype(np.uint8),
        np.ones((3, 3), dtype=np.uint8),
        iterations=1,
    ).astype(np.bool_)
    candidates = np.argwhere(expanded & ~allowed_region)
    if len(candidates) < count:
        raise ValueError("Lasso has too little outside boundary for negative prompts")
    indices = np.rint(np.linspace(0, len(candidates) - 1, count)).astype(np.int32)
    return np.ascontiguousarray(candidates[indices], dtype=np.int32)


def _select_spaced(candidates: NDArray[np.int64], count: int) -> NDArray[np.int32]:
    selected: list[NDArray[np.int64]] = []
    for candidate in candidates:
        if all(int(np.sum((candidate - existing) ** 2)) >= 4 for existing in selected):
            selected.append(candidate)
            if len(selected) == count:
                break
    if len(selected) < count:
        for candidate in candidates:
            if not any(np.array_equal(candidate, existing) for existing in selected):
                selected.append(candidate)
                if len(selected) == count:
                    break
    if len(selected) < count:
        raise ValueError("Lasso has too little interior for positive prompts")
    return np.ascontiguousarray(np.asarray(selected), dtype=np.int32)
