from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

from magicians_eraser.calibration import CleanPlate
from magicians_eraser.compositor import CleanPlateCompositor, CompositorConfig
from magicians_eraser.target_tracking import TargetTrackingPhase, TargetTrackingView
from magicians_eraser.temporal import FramePacket, TargetId, is_result_for_frame


class VanishPhase(Enum):
    IDLE = "idle"
    DISSOLVING = "dissolving"
    VANISHED = "vanished"


@dataclass(frozen=True)
class VanishConfig:
    dissolve_duration_ms: float = 250.0
    compositor: CompositorConfig = CompositorConfig()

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


VanishEvent = VanishStarted | VanishCompleted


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

    @property
    def presentation_message(self) -> str | None:
        if self.phase is VanishPhase.DISSOLVING:
            return "Vanishing…"
        if self.phase is VanishPhase.VANISHED:
            return "Target vanished"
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
    ) -> VanishRender | None:
        del frame, tracking, clean_plate, presented_at_ns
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
            )
            self._events.append(VanishStarted(tracking.target_id, presented_at_ns))
        if tracking.target_id != self._view.target_id:
            return None

        compositor = self._compositor
        started_at_ns = self._started_at_ns
        assert compositor is not None
        assert started_at_ns is not None
        composition = compositor.compose(frame.bgr, result.mask)
        progress = min(
            1.0,
            max(0.0, (presented_at_ns - started_at_ns) / _duration_ns(self._configuration)),
        )
        phase = VanishPhase.VANISHED if progress == 1.0 else VanishPhase.DISSOLVING
        if phase is VanishPhase.VANISHED and not self._completed:
            self._events.append(VanishCompleted(tracking.target_id, presented_at_ns))
            self._completed = True
        self._view = VanishView(
            phase=phase,
            configuration=self._configuration,
            target_id=tracking.target_id,
            dissolve_progress=progress,
            raw_mask=composition.raw_mask,
            validated_mask=composition.validated_mask,
            expanded_mask=composition.expanded_mask,
            feathered_mask=composition.feathered_mask,
            composed_mask=composition.composed_mask,
        )
        return VanishRender(
            frame=FramePacket(
                frame.frame_id,
                frame.captured_at_ns,
                _dissolve(frame.bgr, composition.pixels, progress),
            ),
            view=self._view,
        )

    def reset(self) -> None:
        if self._compositor is not None:
            self._compositor.reset()
        self._compositor = None
        self._started_at_ns = None
        self._completed = False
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
    )


def _duration_ns(configuration: VanishConfig) -> float:
    return configuration.dissolve_duration_ms * 1_000_000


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
