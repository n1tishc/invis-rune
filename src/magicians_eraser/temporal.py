from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

TargetId = str


class TemporalContractError(ValueError):
    """An application-owned temporal value violates its public contract."""


@dataclass(frozen=True)
class FramePacket:
    frame_id: int
    captured_at_ns: int
    bgr: NDArray[np.uint8]

    def __post_init__(self) -> None:
        if self.frame_id < 0 or self.captured_at_ns < 0:
            raise TemporalContractError("frame identity and timestamp must be non-negative")
        if self.bgr.dtype != np.uint8 or self.bgr.ndim != 3 or self.bgr.shape[2] != 3:
            raise TemporalContractError("frame must be an HxWx3 uint8 BGR array")
        object.__setattr__(self, "bgr", _owned_read_only(self.bgr))


@dataclass(frozen=True)
class TargetPrompt:
    points_xy: NDArray[np.float32]
    point_labels: NDArray[np.int8]
    box_xyxy: NDArray[np.float32] | None = None

    def __post_init__(self) -> None:
        points = np.asarray(self.points_xy, dtype=np.float32)
        labels = np.asarray(self.point_labels, dtype=np.int8)
        if points.ndim != 2 or points.shape[1:] != (2,):
            raise TemporalContractError("Target prompt points must be an Nx2 array")
        if labels.ndim != 1 or labels.shape[0] != points.shape[0]:
            raise TemporalContractError("Target prompt labels must match its points")
        if not np.isfinite(points).all() or not np.isin(labels, (0, 1)).all():
            raise TemporalContractError("Target prompt points and labels are invalid")

        box: NDArray[np.float32] | None = None
        if self.box_xyxy is not None:
            box = np.asarray(self.box_xyxy, dtype=np.float32)
            if box.shape != (4,) or not np.isfinite(box).all():
                raise TemporalContractError("Target prompt box must be four finite coordinates")
            if box[0] >= box[2] or box[1] >= box[3]:
                raise TemporalContractError("Target prompt box must have positive area")
        if points.shape[0] == 0 and box is None:
            raise TemporalContractError("Target prompt needs points, a box, or both")

        object.__setattr__(self, "points_xy", _owned_read_only(points))
        object.__setattr__(self, "point_labels", _owned_read_only(labels))
        object.__setattr__(self, "box_xyxy", None if box is None else _owned_read_only(box))


@dataclass(frozen=True)
class MaskCandidate:
    mask: NDArray[np.bool_]
    backend_score: float | None


@dataclass(frozen=True)
class MaskResult:
    target_id: TargetId
    frame_id: int
    captured_at_ns: int
    mask: NDArray[np.bool_]
    backend_score: float | None
    inference_ms: float


def is_result_for_frame(result: MaskResult, frame: FramePacket) -> bool:
    """Whether a temporal result is safe to render on this exact source frame."""

    return result.frame_id == frame.frame_id and result.captured_at_ns == frame.captured_at_ns


class TemporalSegmenter(Protocol):
    def propose(self, frame: FramePacket, prompt: TargetPrompt) -> list[MaskCandidate]: ...

    def initialize(
        self,
        frame: FramePacket,
        target_id: TargetId,
        initial_mask: NDArray[np.bool_],
    ) -> MaskResult: ...

    def track(self, frame: FramePacket) -> MaskResult: ...

    def reset(self) -> None: ...

    def close(self) -> None: ...


def owned_binary_mask(
    mask: NDArray[np.generic], expected_shape: tuple[int, int]
) -> NDArray[np.bool_]:
    if mask.ndim != 2 or mask.shape != expected_shape:
        raise TemporalContractError(
            f"mask shape {mask.shape} does not match frame shape {expected_shape}"
        )
    binary = np.asarray(mask, dtype=np.bool_)
    return _owned_read_only(binary)


def _owned_read_only[Scalar: np.generic](array: NDArray[Scalar]) -> NDArray[Scalar]:
    owned = np.ascontiguousarray(array).copy()
    owned.flags.writeable = False
    return owned
