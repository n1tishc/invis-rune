from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Protocol, cast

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
from magicians_eraser.target_tracking import TargetTrackingPhase, TargetTrackingView
from magicians_eraser.temporal import FramePacket, TargetId, is_result_for_frame


class VanishPhase(Enum):
    IDLE = "idle"
    DISSOLVING = "dissolving"
    VANISHED = "vanished"
    REVEALING = "revealing"
    REVEALED = "revealed"


@dataclass(frozen=True)
class VanishConfig:
    dissolve_duration_ms: float = 250.0
    compositor: CompositorConfig = CompositorConfig()
    hand_protection: HandProtectionConfig = HandProtectionConfig()
    reveal: RevealGestureConfig = RevealGestureConfig()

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


VanishEvent = VanishStarted | VanishCompleted | RevealGestureRequest | RevealCompleted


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
        return None

    @property
    def requires_tracked_frame(self) -> bool:
        return self.phase is not VanishPhase.IDLE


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
        if (
            tracking.phase is not TargetTrackingPhase.TRACKING
            or tracking.target_id is None
            or result is None
            or clean_plate is None
            or not is_result_for_frame(result, frame)
        ):
            return None
        if self._view.phase is VanishPhase.IDLE:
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
            )
            self._events.append(VanishStarted(tracking.target_id, presented_at_ns))
        if tracking.target_id != self._view.target_id:
            return None

        compositor = self._compositor
        started_at_ns = self._started_at_ns
        assert compositor is not None
        assert started_at_ns is not None
        composition = compositor.compose(frame.bgr, result.mask)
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
            self._events.append(VanishCompleted(tracking.target_id, presented_at_ns))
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
                target_id=tracking.target_id,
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
                    self._events.append(RevealCompleted(tracking.target_id, presented_at_ns))
                    self._reveal_completed = True
            pixels = _dissolve(protected, frame.bgr, reveal_progress)
        else:
            pixels = _dissolve(frame.bgr, protected, dissolve_progress)
        self._view = VanishView(
            phase=phase,
            configuration=self._configuration,
            target_id=tracking.target_id,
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
        )
        return VanishRender(
            frame=FramePacket(
                frame.frame_id,
                frame.captured_at_ns,
                pixels,
            ),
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
    )


def _duration_ns(configuration: VanishConfig) -> float:
    return configuration.dissolve_duration_ms * 1_000_000


def _reveal_duration_ns(configuration: VanishConfig) -> float:
    return configuration.reveal.reveal_duration_ms * 1_000_000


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
