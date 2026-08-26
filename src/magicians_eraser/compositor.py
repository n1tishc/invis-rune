from __future__ import annotations

from dataclasses import dataclass
from typing import cast

import cv2
import numpy as np
from numpy.typing import NDArray

CANONICAL_HEIGHT = 720
CANONICAL_WIDTH = 1280
CANONICAL_FRAME_SHAPE = (CANONICAL_HEIGHT, CANONICAL_WIDTH, 3)
CANONICAL_MASK_SHAPE = (CANONICAL_HEIGHT, CANONICAL_WIDTH)
MAX_MASK_EXPANSION_PX = 32
MAX_EDGE_FEATHER_PX = 32


class CompositorContractError(ValueError):
    """A frame, Clean Plate, mask, or configuration violates the public contract."""


class CompositorStateError(RuntimeError):
    """The compositor cannot render in its current lifecycle state."""


@dataclass(frozen=True)
class CompositedFrame:
    """One rendered frame plus the mask stages that produced it."""

    pixels: NDArray[np.uint8]
    raw_mask: NDArray[np.bool_]
    validated_mask: NDArray[np.bool_]
    expanded_mask: NDArray[np.bool_]
    feathered_mask: NDArray[np.bool_]
    composed_mask: NDArray[np.bool_]


@dataclass(frozen=True)
class CompositorConfig:
    """Conservative Target-mask treatment in canonical display pixels."""

    mask_expansion_px: int = 3
    edge_feather_px: int = 3

    def __post_init__(self) -> None:
        if not 0 <= self.mask_expansion_px <= MAX_MASK_EXPANSION_PX:
            raise CompositorContractError(
                f"mask expansion must be between 0 and {MAX_MASK_EXPANSION_PX} pixels"
            )
        if not 0 <= self.edge_feather_px <= MAX_EDGE_FEATHER_PX:
            raise CompositorContractError(
                f"edge feather must be between 0 and {MAX_EDGE_FEATHER_PX} pixels"
            )


class CleanPlateCompositor:
    """Replace a supplied Target mask with pixels from one frozen Clean Plate.

    The boundary deliberately performs no resizing, mirroring, registration, or
    background learning. All three inputs must already share the canonical 720p
    coordinate system.
    """

    def __init__(
        self,
        clean_plate_bgr: NDArray[np.generic],
        configuration: CompositorConfig | None = None,
    ) -> None:
        self._configuration = configuration or CompositorConfig()
        clean_plate = _owned_canonical_frame(
            clean_plate_bgr,
            name="Clean Plate",
        )
        clean_plate.flags.writeable = False
        self._clean_plate: NDArray[np.uint8] | None = clean_plate

    @property
    def configuration(self) -> CompositorConfig:
        return self._configuration

    @property
    def is_ready(self) -> bool:
        return self._clean_plate is not None

    def render(
        self,
        live_frame_bgr: NDArray[np.generic],
        target_mask: NDArray[np.generic],
    ) -> NDArray[np.uint8]:
        return self.compose(live_frame_bgr, target_mask).pixels

    def compose(
        self,
        live_frame_bgr: NDArray[np.generic],
        target_mask: NDArray[np.generic],
    ) -> CompositedFrame:
        """Render one frame and retain every intentional mask stage for Debug Mode."""
        clean_plate = self._clean_plate
        if clean_plate is None:
            raise CompositorStateError("Clean Plate was reset; calibrate before rendering")

        live_frame = _canonical_frame_view(live_frame_bgr, name="live frame")
        mask = _canonical_mask_view(target_mask)
        if not mask.any():
            raise CompositorContractError("Target mask must contain foreground pixels")

        core = _expand_mask(mask, self._configuration.mask_expansion_px)
        output = np.ascontiguousarray(live_frame).copy()
        cv2.copyTo(clean_plate, core, output)
        feathered = _feather_outer_edge(
            output,
            live_frame,
            clean_plate,
            core,
            self._configuration.edge_feather_px,
        )
        raw = _owned_mask(mask)
        validated = _owned_mask(mask)
        expanded = _owned_mask(core > 0)
        return CompositedFrame(
            pixels=output,
            raw_mask=raw,
            validated_mask=validated,
            expanded_mask=expanded,
            feathered_mask=_owned_mask(feathered),
            composed_mask=_owned_mask(expanded | feathered),
        )

    def reset(self) -> None:
        """Discard the frozen plate; repeated resets have the same observable result."""

        self._clean_plate = None


def _owned_canonical_frame(
    frame: NDArray[np.generic],
    *,
    name: str,
) -> NDArray[np.uint8]:
    view = _canonical_frame_view(frame, name=name)
    return np.ascontiguousarray(view).copy()


def _canonical_frame_view(
    frame: NDArray[np.generic],
    *,
    name: str,
) -> NDArray[np.uint8]:
    if frame.dtype != np.uint8 or frame.shape != CANONICAL_FRAME_SHAPE:
        raise CompositorContractError(
            f"{name} must be a {CANONICAL_WIDTH}x{CANONICAL_HEIGHT} uint8 BGR frame; "
            f"received shape={frame.shape}, dtype={frame.dtype}"
        )
    return cast(NDArray[np.uint8], frame)


def _canonical_mask_view(mask: NDArray[np.generic]) -> NDArray[np.bool_]:
    if mask.dtype != np.bool_ or mask.shape != CANONICAL_MASK_SHAPE:
        raise CompositorContractError(
            "Target mask must be a canonical "
            f"{CANONICAL_WIDTH}x{CANONICAL_HEIGHT} bool array; "
            f"received shape={mask.shape}, dtype={mask.dtype}"
        )
    return cast(NDArray[np.bool_], mask)


def _owned_mask(mask: NDArray[np.bool_]) -> NDArray[np.bool_]:
    owned = np.ascontiguousarray(mask).copy()
    owned.flags.writeable = False
    return owned


def _expand_mask(mask: NDArray[np.bool_], expansion_px: int) -> NDArray[np.uint8]:
    binary = mask.astype(np.uint8) * 255
    if expansion_px == 0:
        return binary
    diameter = expansion_px * 2 + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (diameter, diameter))
    return cast(NDArray[np.uint8], cv2.dilate(binary, kernel, iterations=1))


def _feather_outer_edge(
    output: NDArray[np.uint8],
    live_frame: NDArray[np.uint8],
    clean_plate: NDArray[np.uint8],
    core: NDArray[np.uint8],
    feather_px: int,
) -> NDArray[np.bool_]:
    if feather_px == 0:
        return np.zeros(CANONICAL_MASK_SHAPE, dtype=np.bool_)

    kernel_size = feather_px * 2 + 1
    blurred = cv2.GaussianBlur(
        core,
        (kernel_size, kernel_size),
        sigmaX=max(feather_px / 2.0, 0.5),
        borderType=cv2.BORDER_CONSTANT,
    )
    edge = cast(NDArray[np.bool_], (blurred > 0) & (core == 0))
    if not edge.any():
        return edge

    alpha = blurred[edge].astype(np.float32)[:, np.newaxis] / 255.0
    foreground = live_frame[edge].astype(np.float32)
    background = clean_plate[edge].astype(np.float32)
    output[edge] = np.rint(foreground + (background - foreground) * alpha).astype(np.uint8)
    return edge
