from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from numpy.typing import NDArray

from magicians_eraser.hand_observation import HandObservation
from magicians_eraser.lasso import NormalizedPoint

_FINGER_CHAINS = (
    (1, 2, 3, 4),
    (5, 6, 7, 8),
    (9, 10, 11, 12),
    (13, 14, 15, 16),
    (17, 18, 19, 20),
)
_PALM_LANDMARKS = (0, 5, 9, 13, 17)


@dataclass(frozen=True)
class HandProtectionConfig:
    """Conservative visible-hand restoration in canonical display pixels."""

    finger_radius_px: int = 8
    palm_padding_px: int = 3
    edge_feather_px: int = 2

    def __post_init__(self) -> None:
        if self.finger_radius_px <= 0:
            raise ValueError("hand-protection finger radius must be positive")
        if self.palm_padding_px < 0:
            raise ValueError("hand-protection palm padding must not be negative")
        if self.edge_feather_px < 0:
            raise ValueError("hand-protection edge feather must not be negative")


@dataclass(frozen=True)
class HandProtection:
    """The visible-hand support and its feathered raw-frame restoration alpha."""

    mask: NDArray[np.bool_]
    alpha: NDArray[np.float32]


def conservative_hand_protection(
    observation: HandObservation | None,
    shape: tuple[int, int],
    configuration: HandProtectionConfig = HandProtectionConfig(),
) -> HandProtection:
    """Build a narrow current-hand layer without a whole-hand convex hull."""
    height, width = shape
    core = np.zeros(shape, dtype=np.uint8)
    if observation is not None:
        for hand in observation.hands:
            points = tuple(
                NormalizedPoint(landmark.x, landmark.y).to_pixel((width, height))
                for landmark in hand.landmarks
            )
            _draw_finger_capsules(core, points, configuration.finger_radius_px)
            _draw_compact_palm(core, points, configuration.palm_padding_px)
    alpha = _feather(core, configuration.edge_feather_px)
    mask = np.ascontiguousarray(alpha > 0).copy()
    mask.flags.writeable = False
    alpha.flags.writeable = False
    return HandProtection(mask=mask, alpha=alpha)


def _draw_finger_capsules(
    mask: NDArray[np.uint8],
    points: tuple[tuple[int, int], ...],
    radius: int,
) -> None:
    thickness = radius * 2 + 1
    for chain in _FINGER_CHAINS:
        for start, end in zip(chain, chain[1:]):
            cv2.line(mask, points[start], points[end], 255, thickness, cv2.LINE_AA)
        for landmark in chain:
            cv2.circle(mask, points[landmark], radius, 255, -1, cv2.LINE_AA)


def _draw_compact_palm(
    mask: NDArray[np.uint8],
    points: tuple[tuple[int, int], ...],
    padding: int,
) -> None:
    palm = np.array([points[index] for index in _PALM_LANDMARKS], dtype=np.int32)
    cv2.fillConvexPoly(mask, palm, 255, cv2.LINE_AA)
    if padding:
        diameter = padding * 2 + 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (diameter, diameter))
        cv2.dilate(mask, kernel, dst=mask, iterations=1)


def _feather(core: NDArray[np.uint8], feather_px: int) -> NDArray[np.float32]:
    if feather_px == 0:
        return np.ascontiguousarray(core.astype(np.float32) / 255.0)
    kernel_size = feather_px * 2 + 1
    blurred = cv2.GaussianBlur(
        core,
        (kernel_size, kernel_size),
        sigmaX=max(feather_px / 2.0, 0.5),
        borderType=cv2.BORDER_CONSTANT,
    )
    return np.ascontiguousarray(blurred.astype(np.float32) / 255.0)
