from __future__ import annotations

import resource
import sys
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from enum import Enum
from typing import Any, Protocol, Self

import cv2
import numpy as np
from numpy.typing import NDArray

from magicians_eraser.temporal import FramePacket, owned_binary_mask


class CameraError(RuntimeError):
    """The requested live camera cannot satisfy the qualification contract."""


class PreviewDecision(Enum):
    CONTINUE = "continue"
    FREEZE = "freeze"
    CANCEL = "cancel"


@dataclass(frozen=True)
class TargetSeedSelection:
    frame: FramePacket
    mask: NDArray[np.bool_]


class SelectionFrameSource(Protocol):
    def read(self) -> FramePacket | None: ...


class TargetSeedInterface(Protocol):
    def preview(self, frame: FramePacket, *, can_freeze: bool) -> PreviewDecision: ...

    def trace(self, frame: FramePacket) -> NDArray[np.bool_]: ...

    def close(self) -> None: ...


class TargetSeedSelectionSession:
    """Warm the live camera, then bind one traced mask to the exact frozen frame."""

    def __init__(
        self,
        source: SelectionFrameSource,
        interface: TargetSeedInterface,
        *,
        minimum_preview_frames: int = 30,
    ) -> None:
        if minimum_preview_frames < 1:
            raise ValueError("minimum preview frames must be positive")
        self._source = source
        self._interface = interface
        self._minimum_preview_frames = minimum_preview_frames

    def select(self) -> TargetSeedSelection:
        preview_count = 0
        try:
            while (frame := self._source.read()) is not None:
                preview_count += 1
                can_freeze = preview_count >= self._minimum_preview_frames
                decision = self._interface.preview(frame, can_freeze=can_freeze)
                if decision is PreviewDecision.CANCEL:
                    raise CameraError("Target selection cancelled")
                if decision is not PreviewDecision.FREEZE or not can_freeze:
                    continue

                mask = owned_binary_mask(
                    self._interface.trace(frame),
                    (frame.bgr.shape[0], frame.bgr.shape[1]),
                )
                if not mask.any():
                    raise CameraError("Target trace has no foreground pixels")
                return TargetSeedSelection(frame, mask)
        finally:
            self._interface.close()
        raise CameraError("webcam ended before Target selection")


class OpenCVCamera:
    def __init__(
        self,
        capture: Any,
        *,
        width: int,
        height: int,
        clock: Callable[[], int] = time.monotonic_ns,
    ) -> None:
        self._capture = capture
        self._width = width
        self._height = height
        self._frame_id = 0
        self._capture_resolution = (0, 0)
        self._clock = clock

    @property
    def capture_resolution(self) -> tuple[int, int]:
        return self._capture_resolution

    @property
    def canonical_resolution(self) -> tuple[int, int]:
        return self._width, self._height

    @classmethod
    def open(cls, camera_id: int, *, width: int = 1280, height: int = 720) -> Self:
        capture = cv2.VideoCapture(camera_id)
        if not capture.isOpened():
            capture.release()
            raise CameraError(f"camera {camera_id} could not be opened")
        capture.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        capture.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        source = cls(capture, width=width, height=height)
        source._capture_resolution = (
            int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
            int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        )
        return source

    def read(self) -> FramePacket | None:
        available, raw = self._capture.read()
        if not available or raw is None:
            return None
        captured_at_ns = self._clock()
        actual_height, actual_width = raw.shape[:2]
        self._capture_resolution = actual_width, actual_height
        if actual_width * self._height != actual_height * self._width:
            raise CameraError(
                f"camera returned unsupported aspect ratio {actual_width}x{actual_height}; "
                f"qualification requires {self._width}x{self._height}"
            )
        canonical = raw
        if (actual_width, actual_height) != self.canonical_resolution:
            canonical = cv2.resize(
                raw,
                self.canonical_resolution,
                interpolation=cv2.INTER_AREA,
            )
        mirrored = cv2.flip(canonical, 1)
        packet = FramePacket(
            frame_id=self._frame_id,
            captured_at_ns=captured_at_ns,
            bgr=np.asarray(mirrored, dtype=np.uint8),
        )
        self._frame_id += 1
        return packet

    def close(self) -> None:
        if self._capture is None:
            return
        self._capture.release()
        self._capture = None


class LatestValueSlot[SlotValue]:
    """A blocking capacity-one handoff that replaces superseded work."""

    def __init__(self) -> None:
        self._condition = threading.Condition()
        self._latest: SlotValue | None = None
        self._closed = False
        self._dropped_values = 0

    @property
    def dropped_values(self) -> int:
        with self._condition:
            return self._dropped_values

    @property
    def is_closed(self) -> bool:
        with self._condition:
            return self._closed

    def publish(self, value: SlotValue) -> None:
        with self._condition:
            if self._closed:
                return
            if self._latest is not None:
                self._dropped_values += 1
            self._latest = value
            self._condition.notify()

    def receive(self, timeout_seconds: float | None = None) -> SlotValue | None:
        with self._condition:
            self._condition.wait_for(
                lambda: self._latest is not None or self._closed,
                timeout=timeout_seconds,
            )
            value = self._latest
            self._latest = None
            return value

    def close(self) -> None:
        with self._condition:
            self._closed = True
            self._condition.notify_all()


class LatestFrameSlot(LatestValueSlot[FramePacket]):
    """Compatibility name for the application camera handoff."""

    @property
    def dropped_frames(self) -> int:
        return self.dropped_values


class LatestFrameCamera:
    """Continuously drains a camera into a capacity-one latest-frame slot."""

    def __init__(self, source: OpenCVCamera) -> None:
        self._source = source
        self._slot = LatestFrameSlot()
        self._failure: BaseException | None = None
        self._thread = threading.Thread(
            target=self._capture_latest,
            name="latest-camera-frame",
            daemon=True,
        )
        self._thread.start()

    @property
    def capture_resolution(self) -> tuple[int, int]:
        return self._source.capture_resolution

    @property
    def canonical_resolution(self) -> tuple[int, int]:
        return self._source.canonical_resolution

    @property
    def dropped_capture_frames(self) -> int:
        return self._slot.dropped_frames

    def read(self, timeout_seconds: float | None = None) -> FramePacket | None:
        frame = self._slot.receive(timeout_seconds)
        if frame is None and self._failure is not None:
            raise CameraError("camera capture worker failed") from self._failure
        if frame is None and self._slot.is_closed:
            raise CameraError("camera capture ended unexpectedly")
        return frame

    def close(self) -> None:
        self._slot.close()
        self._source.close()
        self._thread.join()

    def _capture_latest(self) -> None:
        try:
            while (frame := self._source.read()) is not None:
                self._slot.publish(frame)
        except BaseException as error:
            self._failure = error
        finally:
            self._slot.close()


class OpenCVQualificationDisplay:
    WINDOW_NAME = "Magician's Eraser — M2 tracker qualification"
    MASK_COLOR = np.array((0, 220, 255), dtype=np.float32)

    def __init__(self) -> None:
        cv2.namedWindow(self.WINDOW_NAME, cv2.WINDOW_NORMAL)

    def present(
        self,
        frame: FramePacket,
        mask: NDArray[np.bool_] | None,
    ) -> tuple[bool, int]:
        displayed = frame.bgr.copy()
        if mask is not None:
            displayed[mask] = np.round(
                displayed[mask].astype(np.float32) * 0.55 + self.MASK_COLOR * 0.45
            ).astype(np.uint8)
        cv2.putText(
            displayed,
            "EdgeTAM MPS qualification | q: stop | numerical report only",
            (24, 38),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        cv2.imshow(self.WINDOW_NAME, displayed)
        key = cv2.waitKey(1) & 0xFF
        return key != ord("q"), time.monotonic_ns()

    def close(self) -> None:
        cv2.destroyWindow(self.WINDOW_NAME)
        cv2.waitKey(1)


class OpenCVTargetSeedSelector:
    WINDOW_NAME = "Target selection | c: freeze | Enter: accept | r: retry | q: cancel"

    def __init__(self) -> None:
        self._window_open = False

    def preview(self, frame: FramePacket, *, can_freeze: bool) -> PreviewDecision:
        self._open_window()
        preview = frame.bgr.copy()
        instruction = (
            "Exposure ready - press c to freeze"
            if can_freeze
            else "Warming camera exposure - please wait"
        )
        cv2.putText(
            preview,
            instruction,
            (24, 38),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        cv2.imshow(self.WINDOW_NAME, preview)
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            return PreviewDecision.CANCEL
        if key in (ord("c"), 10, 13, 32):
            return PreviewDecision.FREEZE
        return PreviewDecision.CONTINUE

    def trace(self, frame: FramePacket) -> NDArray[np.bool_]:
        points: list[tuple[int, int]] = []
        drawing = False

        def on_mouse(event: int, x: int, y: int, flags: int, parameter: object) -> None:
            nonlocal drawing
            if event == cv2.EVENT_LBUTTONDOWN:
                points.clear()
                points.append((x, y))
                drawing = True
            elif event == cv2.EVENT_MOUSEMOVE and drawing:
                points.append((x, y))
            elif event == cv2.EVENT_LBUTTONUP and drawing:
                points.append((x, y))
                drawing = False

        self._open_window()
        cv2.setMouseCallback(self.WINDOW_NAME, on_mouse)
        while True:
            preview = frame.bgr.copy()
            if len(points) > 1:
                polygon = np.asarray(points, dtype=np.int32)
                cv2.polylines(preview, [polygon], False, (0, 220, 255), 3, cv2.LINE_AA)
            cv2.putText(
                preview,
                "Hold left mouse and trace Target | Enter: accept | r: retry",
                (24, 38),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )
            cv2.imshow(self.WINDOW_NAME, preview)
            key = cv2.waitKey(10) & 0xFF
            if key in (ord("q"), 27):
                raise CameraError("Target selection cancelled")
            if key == ord("r"):
                points.clear()
                drawing = False
            if key in (10, 13) and not drawing:
                return binary_target_seed((frame.bgr.shape[0], frame.bgr.shape[1]), points)

    def close(self) -> None:
        if self._window_open:
            cv2.destroyWindow(self.WINDOW_NAME)
            cv2.waitKey(1)
            self._window_open = False

    def _open_window(self) -> None:
        if not self._window_open:
            cv2.namedWindow(self.WINDOW_NAME, cv2.WINDOW_AUTOSIZE)
            self._window_open = True


def binary_target_seed(
    shape: tuple[int, int], points: Sequence[tuple[int, int]]
) -> NDArray[np.bool_]:
    if len(points) < 3:
        raise CameraError("trace at least three points around the Target")
    polygon = np.asarray(points, dtype=np.int32)
    mask = np.zeros(shape, dtype=np.uint8)
    cv2.fillPoly(mask, [polygon], 1)
    if not mask.any():
        raise CameraError("Target trace has no area; press r and try again")
    return np.asarray(mask, dtype=np.bool_)


class PeakProcessMemory:
    """Samples the process high-water RSS exposed by the host operating system."""

    def current_process_bytes(self) -> int:
        maximum_rss = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        return maximum_rss if sys.platform == "darwin" else maximum_rss * 1024
