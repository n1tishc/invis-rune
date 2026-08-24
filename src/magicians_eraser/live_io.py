from __future__ import annotations

import resource
import sys
import threading
import time
from collections.abc import Sequence
from typing import Any, Self

import cv2
import numpy as np
from numpy.typing import NDArray

from magicians_eraser.temporal import FramePacket


class CameraError(RuntimeError):
    """The requested live camera cannot satisfy the qualification contract."""


class OpenCVCamera:
    def __init__(self, capture: Any, *, width: int, height: int) -> None:
        self._capture = capture
        self._width = width
        self._height = height
        self._frame_id = 0
        self._capture_resolution = (0, 0)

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
        captured_at_ns = time.monotonic_ns()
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


class LatestFrameSlot:
    """A blocking capacity-one handoff that replaces superseded capture work."""

    def __init__(self) -> None:
        self._condition = threading.Condition()
        self._latest: FramePacket | None = None
        self._closed = False
        self._dropped_frames = 0

    @property
    def dropped_frames(self) -> int:
        with self._condition:
            return self._dropped_frames

    def publish(self, frame: FramePacket) -> None:
        with self._condition:
            if self._closed:
                return
            if self._latest is not None:
                self._dropped_frames += 1
            self._latest = frame
            self._condition.notify()

    def receive(self) -> FramePacket | None:
        with self._condition:
            self._condition.wait_for(lambda: self._latest is not None or self._closed)
            frame = self._latest
            self._latest = None
            return frame

    def close(self) -> None:
        with self._condition:
            self._closed = True
            self._condition.notify_all()


class LatestFrameCamera:
    """Continuously drains a camera into a capacity-one latest-frame slot."""

    def __init__(self, source: OpenCVCamera) -> None:
        self._source = source
        self._slot = LatestFrameSlot()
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

    def read(self) -> FramePacket | None:
        return self._slot.receive()

    def close(self) -> None:
        self._slot.close()
        self._source.close()
        self._thread.join(timeout=2.0)

    def _capture_latest(self) -> None:
        try:
            while (frame := self._source.read()) is not None:
                self._slot.publish(frame)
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
    WINDOW_NAME = "Trace the Target — Enter: accept | r: retry | q: cancel"

    def select(self, frame: FramePacket) -> NDArray[np.bool_]:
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

        cv2.namedWindow(self.WINDOW_NAME, cv2.WINDOW_NORMAL)
        cv2.setMouseCallback(self.WINDOW_NAME, on_mouse)
        try:
            while True:
                preview = frame.bgr.copy()
                if len(points) > 1:
                    polygon = np.asarray(points, dtype=np.int32)
                    cv2.polylines(preview, [polygon], False, (0, 220, 255), 3, cv2.LINE_AA)
                cv2.putText(
                    preview,
                    "Hold left mouse and trace tightly around the Target",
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
        finally:
            cv2.destroyWindow(self.WINDOW_NAME)
            cv2.waitKey(1)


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
