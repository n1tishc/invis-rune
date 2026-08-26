from __future__ import annotations

from dataclasses import dataclass, replace
from enum import Enum
from typing import Protocol, cast

import cv2
import numpy as np
from numpy.typing import NDArray

from magicians_eraser.calibration import CleanPlate
from magicians_eraser.compositor import CleanPlateCompositor, CompositorConfig
from magicians_eraser.hand_observation import HandObservation
from magicians_eraser.hand_protection import HandProtectionConfig, conservative_hand_protection
from magicians_eraser.reveal import (
    RevealGestureConfig,
    RevealGestureEvidence,
    RevealGestureRecognizer,
    RevealGestureRequest,
)
from magicians_eraser.target_tracking import (
    TargetTrackingFailureReason,
    TargetTrackingPhase,
    TargetTrackingView,
)
from magicians_eraser.temporal import FramePacket, TargetId, is_result_for_frame


class VanishPhase(Enum):
    IDLE = "idle"
    DISSOLVING = "dissolving"
    VANISHED = "vanished"
    REVEALING = "revealing"
    REVEALED = "revealed"
    TRACKING_LOST = "tracking-lost"


class TrackingLossReason(Enum):
    BACKEND_QUALITY = "backend-quality"
    FRAGMENTED_MASK = "fragmented-mask"
    FULL_FRAME_EXIT = "full-frame-exit"
    IDENTITY_UNCERTAIN = "identity-uncertain"
    IMPLAUSIBLE_AREA = "implausible-area"
    IMPLAUSIBLE_MOTION = "implausible-motion"
    OCCLUSION_EXPIRED = "occlusion-expired"
    STALE_MASK = "stale-mask"


@dataclass(frozen=True)
class TrackingLossConfig:
    maximum_result_age_ms: float = 150.0
    occlusion_grace_ms: float = 500.0
    minimum_area_ratio: float = 0.25
    maximum_area_ratio: float = 4.0
    maximum_centroid_shift_fraction: float = 0.35
    maximum_identity_shift_fraction: float = 0.10
    minimum_identity_overlap: float = 0.10
    minimum_recovery_overlap: float = 0.75
    minimum_largest_component_fraction: float = 0.80
    minimum_backend_score: float = 0.05

    def __post_init__(self) -> None:
        if self.maximum_result_age_ms <= 0:
            raise ValueError("maximum Target result age must be positive")
        if self.occlusion_grace_ms < 0:
            raise ValueError("Tracking Loss occlusion grace must not be negative")
        if self.occlusion_grace_ms > 500:
            raise ValueError("Tracking Loss occlusion grace must not exceed 500 ms")
        if not 0 < self.minimum_area_ratio <= 1:
            raise ValueError("minimum Target area ratio must be in (0, 1]")
        if self.maximum_area_ratio < 1:
            raise ValueError("maximum Target area ratio must be at least one")
        if not 0 < self.maximum_centroid_shift_fraction <= 1:
            raise ValueError("maximum Target centroid shift fraction must be in (0, 1]")
        if not 0 < self.maximum_identity_shift_fraction <= self.maximum_centroid_shift_fraction:
            raise ValueError(
                "identity shift fraction must be in (0, maximum Target centroid shift]"
            )
        if not 0 <= self.minimum_identity_overlap <= 1:
            raise ValueError("minimum Target identity overlap must be in [0, 1]")
        if not 0 <= self.minimum_recovery_overlap <= 1:
            raise ValueError("minimum Target recovery overlap must be in [0, 1]")
        if not 0 < self.minimum_largest_component_fraction <= 1:
            raise ValueError("largest Target component fraction must be in (0, 1]")
        if self.minimum_backend_score < 0:
            raise ValueError("minimum backend score must not be negative")


@dataclass(frozen=True)
class VanishConfig:
    dissolve_duration_ms: float = 250.0
    compositor: CompositorConfig = CompositorConfig()
    hand_protection: HandProtectionConfig = HandProtectionConfig()
    reveal: RevealGestureConfig = RevealGestureConfig()
    tracking_loss: TrackingLossConfig = TrackingLossConfig()

    def __post_init__(self) -> None:
        if self.dissolve_duration_ms <= 0:
            raise ValueError("Vanish dissolve duration must be positive")


@dataclass(frozen=True)
class VanishStarted:
    target_id: TargetId
    started_at_ns: int


@dataclass(frozen=True)
class VanishCompleted:
    target_id: TargetId
    completed_at_ns: int


@dataclass(frozen=True)
class RevealCompleted:
    target_id: TargetId
    completed_at_ns: int


@dataclass(frozen=True)
class TrackingLost:
    target_id: TargetId
    reason: TrackingLossReason
    detected_at_ns: int


VanishEvent = (
    VanishStarted | VanishCompleted | RevealGestureRequest | RevealCompleted | TrackingLost
)


@dataclass(frozen=True)
class VanishView:
    phase: VanishPhase
    configuration: VanishConfig
    target_id: TargetId | None
    dissolve_progress: float
    raw_mask: NDArray[np.bool_] | None
    validated_mask: NDArray[np.bool_] | None
    expanded_mask: NDArray[np.bool_] | None
    feathered_mask: NDArray[np.bool_] | None
    composed_mask: NDArray[np.bool_] | None
    hand_protection_mask: NDArray[np.bool_] | None
    protected_vanish_mask: NDArray[np.bool_] | None
    reveal_progress: float
    reveal_cooldown_remaining_ms: float
    reveal_evidence: tuple[RevealGestureEvidence, ...]
    tracking_loss_reason: TrackingLossReason | None
    occlusion_grace_remaining_ms: float

    @property
    def presentation_message(self) -> str | None:
        if self.phase is VanishPhase.DISSOLVING:
            return "Vanishing…"
        if self.phase is VanishPhase.VANISHED:
            return "Target vanished"
        if self.phase is VanishPhase.REVEALING:
            return "Revealing…"
        if self.phase is VanishPhase.REVEALED:
            return "Target revealed"
        if self.phase is VanishPhase.TRACKING_LOST:
            return "Tracking lost — lasso again"
        return None

    @property
    def requires_tracked_frame(self) -> bool:
        return self.phase in (
            VanishPhase.DISSOLVING,
            VanishPhase.VANISHED,
            VanishPhase.REVEALING,
            VanishPhase.REVEALED,
        )


@dataclass(frozen=True)
class VanishRender:
    frame: FramePacket
    view: VanishView


class VanishCoordinatorProtocol(Protocol):
    @property
    def view(self) -> VanishView: ...

    @property
    def events(self) -> tuple[VanishEvent, ...]: ...

    def render(
        self,
        frame: FramePacket,
        tracking: TargetTrackingView,
        clean_plate: CleanPlate | None,
        *,
        presented_at_ns: int,
        hand_observation: HandObservation | None = None,
    ) -> VanishRender | None: ...

    def reset(self) -> None: ...

    def close(self) -> None: ...


class NullVanishCoordinator:
    def __init__(self, configuration: VanishConfig = VanishConfig()) -> None:
        self._view = _idle_view(configuration)

    @property
    def view(self) -> VanishView:
        return self._view

    @property
    def events(self) -> tuple[VanishEvent, ...]:
        return ()

    def render(
        self,
        frame: FramePacket,
        tracking: TargetTrackingView,
        clean_plate: CleanPlate | None,
        *,
        presented_at_ns: int,
        hand_observation: HandObservation | None = None,
    ) -> VanishRender | None:
        del frame, tracking, clean_plate, presented_at_ns, hand_observation
        return None

    def reset(self) -> None:
        pass

    def close(self) -> None:
        pass


class VanishCoordinator:
    """Dissolves one frame-correct tracked Target into a frozen Clean Plate."""

    def __init__(self, configuration: VanishConfig = VanishConfig()) -> None:
        self._configuration = configuration
        self._view = _idle_view(configuration)
        self._events: list[VanishEvent] = []
        self._compositor: CleanPlateCompositor | None = None
        self._started_at_ns: int | None = None
        self._completed = False
        self._vanished_at_ns: int | None = None
        self._reveal_started_at_ns: int | None = None
        self._reveal_completed = False
        self._reveal = RevealGestureRecognizer(configuration.reveal)
        self._last_confident_mask: NDArray[np.bool_] | None = None
        self._last_confident_motion: tuple[float, float] | None = None
        self._occluded_since_ns: int | None = None
        self._tracking_loss_emitted = False

    @property
    def view(self) -> VanishView:
        return self._view

    @property
    def events(self) -> tuple[VanishEvent, ...]:
        return tuple(self._events)

    def render(
        self,
        frame: FramePacket,
        tracking: TargetTrackingView,
        clean_plate: CleanPlate | None,
        *,
        presented_at_ns: int,
        hand_observation: HandObservation | None = None,
    ) -> VanishRender | None:
        result = tracking.result
        if self._view.phase is VanishPhase.IDLE:
            if (
                tracking.phase is not TargetTrackingPhase.TRACKING
                or tracking.target_id is None
                or result is None
                or clean_plate is None
                or not is_result_for_frame(result, frame)
            ):
                return None
            self._compositor = CleanPlateCompositor(
                clean_plate.pixels,
                self._configuration.compositor,
            )
            self._started_at_ns = presented_at_ns
            self._view = VanishView(
                phase=VanishPhase.DISSOLVING,
                configuration=self._configuration,
                target_id=tracking.target_id,
                dissolve_progress=0.0,
                raw_mask=None,
                validated_mask=None,
                expanded_mask=None,
                feathered_mask=None,
                composed_mask=None,
                hand_protection_mask=None,
                protected_vanish_mask=None,
                reveal_progress=0.0,
                reveal_cooldown_remaining_ms=0.0,
                reveal_evidence=(),
                tracking_loss_reason=None,
                occlusion_grace_remaining_ms=0.0,
            )
            self._events.append(VanishStarted(tracking.target_id, presented_at_ns))
        if self._view.phase is VanishPhase.TRACKING_LOST:
            return self._raw_render(frame)
        target_id = self._view.target_id
        assert target_id is not None
        if (
            tracking.phase is not TargetTrackingPhase.TRACKING
            or tracking.target_id != target_id
            or result is None
        ):
            tracking_failure_loss_reason = (
                TrackingLossReason.STALE_MASK
                if tracking.failure_reason is TargetTrackingFailureReason.STALE_RESULT
                else TrackingLossReason.IDENTITY_UNCERTAIN
            )
            return self._tracking_lost(
                frame,
                tracking_failure_loss_reason,
                presented_at_ns,
            )
        if not is_result_for_frame(result, frame):
            if tracking.result_frame is not None and is_result_for_frame(
                result,
                tracking.result_frame,
            ):
                return None
            return self._tracking_lost(frame, TrackingLossReason.STALE_MASK, presented_at_ns)
        if _result_age_ns(frame, presented_at_ns) > _maximum_result_age_ns(self._configuration):
            return self._tracking_lost(frame, TrackingLossReason.STALE_MASK, presented_at_ns)
        if not result.mask.any():
            return self._render_occlusion(frame, presented_at_ns)
        loss_reason = self._confident_mask_loss_reason(result.mask, result.backend_score, frame)
        if loss_reason is not None:
            return self._tracking_lost(frame, loss_reason, presented_at_ns)

        compositor = self._compositor
        started_at_ns = self._started_at_ns
        assert compositor is not None
        assert started_at_ns is not None
        composition = compositor.compose(frame.bgr, result.mask)
        previous_mask = self._last_confident_mask
        self._last_confident_mask = result.mask
        self._last_confident_motion = (
            None if previous_mask is None else _centroid_motion(previous_mask, result.mask)
        )
        self._occluded_since_ns = None
        height, width = frame.bgr.shape[:2]
        current_hand_observation = (
            hand_observation
            if hand_observation is not None and hand_observation.is_for_frame(frame)
            else None
        )
        protection = conservative_hand_protection(
            current_hand_observation,
            (height, width),
            self._configuration.hand_protection,
        )
        protected_vanish_mask = np.ascontiguousarray(
            composition.composed_mask & ~protection.mask
        ).copy()
        protected_vanish_mask.flags.writeable = False
        protected = _restore_visible_hands(
            composition.pixels,
            frame.bgr,
            composition.composed_mask,
            protection.alpha,
        )
        if self._view.phase in (VanishPhase.REVEALING, VanishPhase.REVEALED):
            dissolve_progress = 1.0
            phase = self._view.phase
        else:
            dissolve_progress = min(
                1.0,
                max(
                    0.0,
                    (presented_at_ns - started_at_ns) / _duration_ns(self._configuration),
                ),
            )
            phase = VanishPhase.VANISHED if dissolve_progress == 1.0 else VanishPhase.DISSOLVING
        if phase is VanishPhase.VANISHED and not self._completed:
            self._events.append(VanishCompleted(target_id, presented_at_ns))
            self._completed = True
            self._vanished_at_ns = presented_at_ns
        reveal_progress = 0.0
        reveal_cooldown_remaining_ms = 0.0
        if phase is VanishPhase.VANISHED:
            vanished_at_ns = self._vanished_at_ns
            assert vanished_at_ns is not None
            reveal_cooldown_remaining_ms = self._reveal.cooldown_remaining_ms(
                vanished_at_ns=vanished_at_ns,
                observed_at_ns=presented_at_ns,
            )
            request = self._reveal.observe(
                current_hand_observation,
                target_id=target_id,
                target_mask=result.mask,
                vanished_at_ns=vanished_at_ns,
                observed_at_ns=presented_at_ns,
            )
            if request is not None:
                self._events.append(request)
                self._reveal_started_at_ns = presented_at_ns
                phase = VanishPhase.REVEALING
        if phase in (VanishPhase.REVEALING, VanishPhase.REVEALED):
            reveal_started_at_ns = self._reveal_started_at_ns
            assert reveal_started_at_ns is not None
            reveal_progress = min(
                1.0,
                max(
                    0.0,
                    (presented_at_ns - reveal_started_at_ns)
                    / _reveal_duration_ns(self._configuration),
                ),
            )
            if reveal_progress == 1.0:
                phase = VanishPhase.REVEALED
                if not self._reveal_completed:
                    self._events.append(RevealCompleted(target_id, presented_at_ns))
                    self._reveal_completed = True
            pixels = _dissolve(protected, frame.bgr, reveal_progress)
        else:
            pixels = _dissolve(frame.bgr, protected, dissolve_progress)
        self._view = VanishView(
            phase=phase,
            configuration=self._configuration,
            target_id=target_id,
            dissolve_progress=dissolve_progress,
            raw_mask=composition.raw_mask,
            validated_mask=composition.validated_mask,
            expanded_mask=composition.expanded_mask,
            feathered_mask=composition.feathered_mask,
            composed_mask=composition.composed_mask,
            hand_protection_mask=protection.mask,
            protected_vanish_mask=protected_vanish_mask,
            reveal_progress=reveal_progress,
            reveal_cooldown_remaining_ms=reveal_cooldown_remaining_ms,
            reveal_evidence=self._reveal.evidence,
            tracking_loss_reason=None,
            occlusion_grace_remaining_ms=0.0,
        )
        return VanishRender(
            frame=FramePacket(
                frame.frame_id,
                frame.captured_at_ns,
                pixels,
            ),
            view=self._view,
        )

    def _render_occlusion(self, frame: FramePacket, presented_at_ns: int) -> VanishRender:
        last_mask = self._last_confident_mask
        if last_mask is not None and _touches_frame_edge(last_mask):
            return self._tracking_lost(frame, TrackingLossReason.FULL_FRAME_EXIT, presented_at_ns)
        if self._occluded_since_ns is None:
            self._occluded_since_ns = presented_at_ns
        elapsed_ns = presented_at_ns - self._occluded_since_ns
        grace_ns = _occlusion_grace_ns(self._configuration)
        if elapsed_ns >= grace_ns:
            return self._tracking_lost(frame, TrackingLossReason.OCCLUSION_EXPIRED, presented_at_ns)
        remaining_ms = (grace_ns - elapsed_ns) / 1_000_000
        self._view = self._cleared_transient_view(
            tracking_loss_reason=None,
            occlusion_grace_remaining_ms=remaining_ms,
        )
        return self._raw_render(frame)

    def _confident_mask_loss_reason(
        self,
        mask: NDArray[np.bool_],
        backend_score: float | None,
        frame: FramePacket,
    ) -> TrackingLossReason | None:
        configuration = self._configuration.tracking_loss
        if backend_score is not None and backend_score < configuration.minimum_backend_score:
            return TrackingLossReason.BACKEND_QUALITY
        if _largest_component_fraction(mask) < configuration.minimum_largest_component_fraction:
            return TrackingLossReason.FRAGMENTED_MASK
        previous = self._last_confident_mask
        if previous is None:
            return None
        overlap = _mask_iou(previous, mask)
        if self._occluded_since_ns is not None and overlap < configuration.minimum_recovery_overlap:
            return TrackingLossReason.IDENTITY_UNCERTAIN
        previous_area = int(np.count_nonzero(previous))
        current_area = int(np.count_nonzero(mask))
        area_ratio = current_area / previous_area
        if not configuration.minimum_area_ratio <= area_ratio <= configuration.maximum_area_ratio:
            return TrackingLossReason.IMPLAUSIBLE_AREA
        centroid_shift = _centroid_shift_fraction(
            previous,
            mask,
            cast(tuple[int, int], frame.bgr.shape[:2]),
        )
        if (
            centroid_shift <= configuration.maximum_identity_shift_fraction
            and overlap < configuration.minimum_identity_overlap
            and not _continues_motion(self._last_confident_motion, _centroid_motion(previous, mask))
        ):
            return TrackingLossReason.IDENTITY_UNCERTAIN
        if centroid_shift > configuration.maximum_centroid_shift_fraction:
            return TrackingLossReason.IMPLAUSIBLE_MOTION
        return None

    def _tracking_lost(
        self,
        frame: FramePacket,
        reason: TrackingLossReason,
        presented_at_ns: int,
    ) -> VanishRender:
        target_id = self._view.target_id
        assert target_id is not None
        if not self._tracking_loss_emitted:
            self._events.append(TrackingLost(target_id, reason, presented_at_ns))
            self._tracking_loss_emitted = True
        self._view = self._cleared_transient_view(
            phase=VanishPhase.TRACKING_LOST,
            tracking_loss_reason=reason,
            occlusion_grace_remaining_ms=0.0,
        )
        return self._raw_render(frame)

    def _cleared_transient_view(
        self,
        *,
        phase: VanishPhase | None = None,
        tracking_loss_reason: TrackingLossReason | None,
        occlusion_grace_remaining_ms: float,
    ) -> VanishView:
        return replace(
            self._view,
            phase=self._view.phase if phase is None else phase,
            raw_mask=None,
            validated_mask=None,
            expanded_mask=None,
            feathered_mask=None,
            composed_mask=None,
            hand_protection_mask=None,
            protected_vanish_mask=None,
            reveal_progress=0.0,
            reveal_cooldown_remaining_ms=0.0,
            reveal_evidence=(),
            tracking_loss_reason=tracking_loss_reason,
            occlusion_grace_remaining_ms=occlusion_grace_remaining_ms,
        )

    def _raw_render(self, frame: FramePacket) -> VanishRender:
        return VanishRender(
            frame=FramePacket(frame.frame_id, frame.captured_at_ns, frame.bgr.copy()),
            view=self._view,
        )

    def reset(self) -> None:
        if self._compositor is not None:
            self._compositor.reset()
        self._compositor = None
        self._started_at_ns = None
        self._completed = False
        self._vanished_at_ns = None
        self._reveal_started_at_ns = None
        self._reveal_completed = False
        self._reveal.reset()
        self._last_confident_mask = None
        self._last_confident_motion = None
        self._occluded_since_ns = None
        self._tracking_loss_emitted = False
        self._view = _idle_view(self._configuration)

    def close(self) -> None:
        self.reset()


def _idle_view(configuration: VanishConfig) -> VanishView:
    return VanishView(
        phase=VanishPhase.IDLE,
        configuration=configuration,
        target_id=None,
        dissolve_progress=0.0,
        raw_mask=None,
        validated_mask=None,
        expanded_mask=None,
        feathered_mask=None,
        composed_mask=None,
        hand_protection_mask=None,
        protected_vanish_mask=None,
        reveal_progress=0.0,
        reveal_cooldown_remaining_ms=0.0,
        reveal_evidence=(),
        tracking_loss_reason=None,
        occlusion_grace_remaining_ms=0.0,
    )


def _duration_ns(configuration: VanishConfig) -> float:
    return configuration.dissolve_duration_ms * 1_000_000


def _reveal_duration_ns(configuration: VanishConfig) -> float:
    return configuration.reveal.reveal_duration_ms * 1_000_000


def _occlusion_grace_ns(configuration: VanishConfig) -> float:
    return configuration.tracking_loss.occlusion_grace_ms * 1_000_000


def _maximum_result_age_ns(configuration: VanishConfig) -> float:
    return configuration.tracking_loss.maximum_result_age_ms * 1_000_000


def _result_age_ns(frame: FramePacket, presented_at_ns: int) -> int:
    return max(0, presented_at_ns - frame.captured_at_ns)


def _touches_frame_edge(mask: NDArray[np.bool_]) -> bool:
    return bool(mask[0].any() or mask[-1].any() or mask[:, 0].any() or mask[:, -1].any())


def _largest_component_fraction(mask: NDArray[np.bool_]) -> float:
    total = int(np.count_nonzero(mask))
    component_count, _labels, statistics, _centroids = cv2.connectedComponentsWithStats(
        mask.astype(np.uint8),
        connectivity=8,
    )
    if component_count <= 1:
        return 0.0
    largest = int(statistics[1:, cv2.CC_STAT_AREA].max())
    return largest / total


def _centroid_shift_fraction(
    previous: NDArray[np.bool_],
    current: NDArray[np.bool_],
    frame_shape: tuple[int, int],
) -> float:
    motion = _centroid_motion(previous, current)
    diagonal = float(np.hypot(*frame_shape))
    return float(np.hypot(*motion) / diagonal)


def _centroid_motion(
    previous: NDArray[np.bool_],
    current: NDArray[np.bool_],
) -> tuple[float, float]:
    previous_centroid = np.argwhere(previous).mean(axis=0)
    current_centroid = np.argwhere(current).mean(axis=0)
    return (
        float(current_centroid[0] - previous_centroid[0]),
        float(current_centroid[1] - previous_centroid[1]),
    )


def _continues_motion(
    previous: tuple[float, float] | None,
    current: tuple[float, float],
) -> bool:
    if previous is None:
        return False
    previous_distance = float(np.hypot(*previous))
    current_distance = float(np.hypot(*current))
    if previous_distance == 0.0 or current_distance == 0.0:
        return False
    distance_ratio = current_distance / previous_distance
    dot_product = previous[0] * current[0] + previous[1] * current[1]
    return 0.25 <= distance_ratio <= 4.0 and dot_product > 0.0


def _mask_iou(left: NDArray[np.bool_], right: NDArray[np.bool_]) -> float:
    intersection = int(np.count_nonzero(left & right))
    union = int(np.count_nonzero(left | right))
    return 0.0 if union == 0 else intersection / union


def _dissolve(
    live_frame: NDArray[np.uint8],
    composited_frame: NDArray[np.uint8],
    progress: float,
) -> NDArray[np.uint8]:
    if progress == 0.0:
        return live_frame.copy()
    if progress == 1.0:
        return composited_frame.copy()
    return np.rint(
        live_frame.astype(np.float32) * (1.0 - progress)
        + composited_frame.astype(np.float32) * progress
    ).astype(np.uint8)


def _restore_visible_hands(
    composited_frame: NDArray[np.uint8],
    live_frame: NDArray[np.uint8],
    composed_mask: NDArray[np.bool_],
    protection_alpha: NDArray[np.float32],
) -> NDArray[np.uint8]:
    alpha = np.where(composed_mask, protection_alpha, 0.0)[..., np.newaxis]
    return cast(
        NDArray[np.uint8],
        np.rint(
            composited_frame.astype(np.float32) * (1.0 - alpha)
            + live_frame.astype(np.float32) * alpha
        ).astype(np.uint8),
    )
