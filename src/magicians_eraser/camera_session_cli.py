from __future__ import annotations

import argparse
import sys
import threading
from collections.abc import Sequence
from pathlib import Path

import cv2
import numpy as np
from numpy.typing import NDArray

from magicians_eraser.calibration import (
    CalibrationPhase,
    CalibrationRejectionReason,
)
from magicians_eraser.camera_session import (
    CameraCommand,
    CameraSession,
    CameraSessionConfig,
    DisplayDiagnostics,
    IdentityFrameProcessor,
    ProcessedFrame,
)
from magicians_eraser.hand_observation import (
    HandObservation,
    MediaPipeHandObserver,
    ObservedHand,
)
from magicians_eraser.lasso import NormalizedPoint
from magicians_eraser.live_io import CameraError, LatestFrameCamera, OpenCVCamera
from magicians_eraser.runtime import verify_runtime


def parse_camera_session_config(arguments: Sequence[str] | None = None) -> CameraSessionConfig:
    parser = argparse.ArgumentParser(description="Run the stable mirrored 720p camera session.")
    parser.add_argument("--camera", type=int, default=0, help="local webcam identifier")
    parser.add_argument("--width", type=int, choices=(1280,), default=1280)
    parser.add_argument("--height", type=int, choices=(720,), default=720)
    parser.add_argument(
        "--hand-model",
        type=Path,
        default=CameraSessionConfig().hand_model_path,
        help="local MediaPipe Hand Landmarker task",
    )
    options = parser.parse_args(arguments)
    return CameraSessionConfig(
        camera_id=options.camera,
        width=options.width,
        height=options.height,
        hand_model_path=options.hand_model,
    )


class OpenCVCameraSessionDisplay:
    WINDOW_NAME = "Magician's Eraser | c: capture | Esc: cancel | r: reset | d: debug | q: quit"

    def __init__(self) -> None:
        if threading.current_thread() is not threading.main_thread():
            raise RuntimeError("native camera display must be created on the main thread")
        self._owner_thread = threading.get_ident()
        cv2.namedWindow(self.WINDOW_NAME, cv2.WINDOW_AUTOSIZE)

    def show(
        self,
        frame: ProcessedFrame,
        diagnostics: DisplayDiagnostics,
        *,
        debug: bool,
    ) -> None:
        self._require_owner_thread()
        displayed = render_camera_frame(frame, diagnostics, debug=debug)
        if debug:
            lines = [
                f"camera={diagnostics.configuration.camera_id} "
                f"requested={diagnostics.configuration.width}x{diagnostics.configuration.height}",
                f"capture={_resolution(diagnostics.capture_resolution)} "
                f"display={_resolution(diagnostics.canonical_resolution)}",
                f"frame={frame.frame.frame_id} "
                f"capture interval={diagnostics.capture_interval_ms:.1f} ms "
                f"display interval={diagnostics.display_interval_ms:.1f} ms",
                f"processing={diagnostics.processing_ms:.1f} ms "
                f"end-to-end={diagnostics.end_to_end_ms:.1f} ms",
                f"drops capture={diagnostics.dropped_capture_frames} "
                f"processing={diagnostics.dropped_processing_frames} "
                f"display={diagnostics.dropped_display_frames} "
                f"hands={diagnostics.dropped_hand_frames}",
                f"session={diagnostics.calibration.session_state.value} "
                f"calibration={diagnostics.calibration.phase.value} "
                f"burst={diagnostics.calibration.captured_frames}/"
                f"{diagnostics.calibration.configuration.burst_size}",
                "calibration thresholds "
                f"motion<={diagnostics.calibration.configuration.maximum_motion_score:.2f} "
                "sharpness>="
                f"{diagnostics.calibration.configuration.minimum_sharpness_score:.2f} "
                "exposure<="
                f"{diagnostics.calibration.configuration.maximum_exposure_range:.2f}",
            ]
            measurements = diagnostics.calibration.measurements
            if measurements is not None:
                lines.append(
                    f"calibration motion={measurements.motion_score:.2f} "
                    f"sharpness={measurements.minimum_sharpness_score:.2f} "
                    f"exposure range={measurements.exposure_range:.2f}"
                )
            if diagnostics.calibration.rejection_reasons:
                lines.append(
                    "rejected: "
                    + ", ".join(
                        rejection_reason_label(reason)
                        for reason in diagnostics.calibration.rejection_reasons
                    )
                )
            debug_observation = diagnostics.hand_debug_observation
            if debug_observation is None:
                lines.append("hands=waiting")
            else:
                lines.append(
                    f"hands source frame={debug_observation.source_frame_id} "
                    f"count={len(debug_observation.hands)} "
                    f"callback={debug_observation.callback_ms:.1f} ms"
                )
            lines.append(
                f"lasso={diagnostics.lasso.phase.value} "
                f"owner={diagnostics.lasso.controlling_hand or 'none'} "
                f"points={len(diagnostics.lasso.sampled_points)}"
            )
            lines.append(
                "lasso thresholds "
                f"sample={diagnostics.lasso.configuration.sample_distance:.3f} "
                f"duration>={diagnostics.lasso.configuration.minimum_duration_ms:.0f} ms "
                f"length>={diagnostics.lasso.configuration.minimum_path_length:.3f} "
                f"area>={diagnostics.lasso.configuration.minimum_area:.4f}"
            )
            if diagnostics.lasso.rejection_reason is not None:
                lines.append(f"lasso rejected: {diagnostics.lasso.rejection_reason.value}")
            if diagnostics.lasso.cancellation_reason is not None:
                lines.append(f"lasso cancelled: {diagnostics.lasso.cancellation_reason.value}")
            if diagnostics.lasso.geometry is not None:
                geometry = diagnostics.lasso.geometry
                lines.append(
                    f"lasso geometry duration={geometry.duration_ms:.1f} ms "
                    f"length={geometry.path_length:.3f} area={geometry.area:.4f} "
                    f"valid={int(geometry.geometrically_valid)}"
                )
            for index, line in enumerate(lines):
                cv2.putText(
                    displayed,
                    line,
                    (24, 36 + index * 28),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.62,
                    (255, 255, 255),
                    2,
                    cv2.LINE_AA,
                )
        presentation_message = (
            diagnostics.lasso.presentation_message or calibration_presentation_message(diagnostics)
        )
        if presentation_message:
            cv2.putText(
                displayed,
                presentation_message,
                (24, displayed.shape[0] - 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )
        cv2.imshow(self.WINDOW_NAME, displayed)

    def poll(self) -> CameraCommand:
        self._require_owner_thread()
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            return CameraCommand.QUIT
        if key == ord("d"):
            return CameraCommand.TOGGLE_DEBUG
        if key == ord("c"):
            return CameraCommand.CAPTURE_CLEAN_PLATE
        if key == ord("r"):
            return CameraCommand.RESET_SESSION
        if key == 27:
            return CameraCommand.CANCEL_LASSO
        return CameraCommand.CONTINUE

    def close(self) -> None:
        self._require_owner_thread()
        cv2.destroyWindow(self.WINDOW_NAME)
        cv2.waitKey(1)

    def _require_owner_thread(self) -> None:
        if threading.get_ident() != self._owner_thread:
            raise RuntimeError("native camera display must run on its creating main thread")


def camera_main(arguments: Sequence[str] | None = None) -> int:
    try:
        configuration = parse_camera_session_config(arguments)
        verify_runtime()
        hand_observer = MediaPipeHandObserver.open(
            configuration.hand_model_path,
            configuration.hand_observation,
        )
        try:
            camera = OpenCVCamera.open(
                configuration.camera_id,
                width=configuration.width,
                height=configuration.height,
            )
        except Exception:
            hand_observer.close()
            raise
        source = LatestFrameCamera(camera)
        try:
            initial_frame = source.read(timeout_seconds=2.0)
            if initial_frame is None:
                raise CameraError("camera returned no frame within 2 seconds")
            display = OpenCVCameraSessionDisplay()
        except Exception:
            source.close()
            hand_observer.close()
            raise
        print(
            f"Camera {configuration.camera_id}: requested "
            f"{configuration.width}x{configuration.height}; actual "
            f"{_resolution(source.capture_resolution)}; canonical "
            f"{_resolution(source.canonical_resolution)}"
        )
        result = CameraSession(
            configuration=configuration,
            source=source,
            processor=IdentityFrameProcessor(),
            display=display,
            hand_observer=hand_observer,
        ).run(initial_frame=initial_frame)
    except (OSError, RuntimeError, ValueError) as error:
        print(f"Camera session failed: {error}", file=sys.stderr)
        return 2

    print(f"Displayed frames: {result.displayed_frames}")
    print(
        "Drops: "
        f"capture={result.dropped_capture_frames}, "
        f"processing={result.dropped_processing_frames}, "
        f"display={result.dropped_display_frames}, "
        f"hands={result.dropped_hand_frames}"
    )
    print(
        f"Timing p50: capture interval={result.capture_interval_p50_ms:.1f} ms, "
        f"display interval={result.display_interval_p50_ms:.1f} ms, "
        f"processing={result.processing_p50_ms:.1f} ms"
    )
    print(
        f"End-to-end: p50={result.end_to_end_p50_ms:.1f} ms, p95={result.end_to_end_p95_ms:.1f} ms"
    )
    print(f"Session state: {result.session_state.value}")
    return 0


def _resolution(resolution: tuple[int, int]) -> str:
    return f"{resolution[0]}x{resolution[1]}"


def render_camera_frame(
    frame: ProcessedFrame,
    diagnostics: DisplayDiagnostics,
    *,
    debug: bool = False,
) -> NDArray[np.uint8]:
    if calibration_confirmation_visible(diagnostics) and diagnostics.clean_plate is not None:
        rendered = diagnostics.clean_plate.pixels.copy()
    else:
        rendered = frame.frame.bgr.copy()
    _draw_lasso_trail(rendered, diagnostics.lasso.sampled_points)
    if debug and diagnostics.hand_debug_observation is not None:
        _draw_hand_debug_panel(rendered, diagnostics.hand_debug_observation)
    return rendered


def _draw_lasso_trail(
    image: NDArray[np.uint8],
    points: tuple[NormalizedPoint, ...],
) -> None:
    if not points:
        return
    height, width = image.shape[:2]
    pixels = np.array(
        [
            (
                min(width - 1, max(0, round(point.x * (width - 1)))),
                min(height - 1, max(0, round(point.y * (height - 1)))),
            )
            for point in points
        ],
        dtype=np.int32,
    )
    if len(pixels) == 1:
        cv2.circle(image, tuple(pixels[0]), 5, (0, 255, 255), -1, cv2.LINE_AA)
    else:
        cv2.polylines(image, (pixels,), False, (0, 255, 255), 4, cv2.LINE_AA)


_HAND_CONNECTIONS = (
    (0, 1),
    (1, 2),
    (2, 3),
    (3, 4),
    (0, 5),
    (5, 6),
    (6, 7),
    (7, 8),
    (5, 9),
    (9, 10),
    (10, 11),
    (11, 12),
    (9, 13),
    (13, 14),
    (14, 15),
    (15, 16),
    (13, 17),
    (17, 18),
    (18, 19),
    (19, 20),
    (0, 17),
)


def _draw_hand_debug_panel(image: NDArray[np.uint8], observation: HandObservation) -> None:
    height, width = image.shape[:2]
    panel_width = max(2, round(width * 0.28))
    panel_height = max(2, round(height * 0.38))
    panel_left = max(0, width - panel_width - 12)
    panel_top = min(12, max(0, height - panel_height))
    cv2.rectangle(
        image,
        (panel_left, panel_top),
        (width - 1, min(height - 1, panel_top + panel_height)),
        (20, 20, 20),
        -1,
    )
    for hand in observation.hands:
        points = tuple(
            _panel_pixel(
                landmark.x,
                landmark.y,
                panel_left,
                panel_top,
                panel_width,
                panel_height,
            )
            for landmark in hand.landmarks
        )
        for start, finish in _HAND_CONNECTIONS:
            cv2.line(image, points[start], points[finish], (0, 220, 255), 2, cv2.LINE_AA)
        for point in points:
            cv2.circle(image, point, 3, (0, 255, 0), -1, cv2.LINE_AA)
        _draw_hand_label(image, hand, points[0])


def _draw_hand_label(image: NDArray[np.uint8], hand: ObservedHand, wrist: tuple[int, int]) -> None:
    label = (
        f"{hand.hand_id} {hand.handedness.value} "
        f"pinch={hand.pinch_ratio:.2f}/{int(hand.pinching)} "
        f"open={int(hand.open_palm)}"
    )
    cv2.putText(
        image,
        label,
        (wrist[0] + 8, max(20, wrist[1] - 8)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (0, 220, 255),
        1,
        cv2.LINE_AA,
    )


def _panel_pixel(
    x: float,
    y: float,
    left: int,
    top: int,
    width: int,
    height: int,
) -> tuple[int, int]:
    return (
        left + min(width - 1, max(0, round(x * (width - 1)))),
        top + min(height - 1, max(0, round(y * (height - 1)))),
    )


def calibration_presentation_message(diagnostics: DisplayDiagnostics) -> str | None:
    calibration = diagnostics.calibration
    if calibration.phase is CalibrationPhase.WAITING:
        return "Remove the Target, then press c to capture the Clean Plate"
    if calibration.phase is CalibrationPhase.CAPTURING:
        return (
            f"Capturing Clean Plate {calibration.captured_frames}/"
            f"{calibration.configuration.burst_size} — hold still"
        )
    if calibration.phase is CalibrationPhase.VALIDATING:
        return "Validating Clean Plate — hold still"
    if calibration.phase is CalibrationPhase.REJECTED:
        return "Calibration rejected — Retry with a still, well-lit scene"
    if calibration_confirmation_visible(diagnostics):
        return "Calibrated"
    return None


def calibration_confirmation_visible(diagnostics: DisplayDiagnostics) -> bool:
    calibrated_at_ns = diagnostics.calibration.calibrated_at_ns
    if calibrated_at_ns is None:
        return False
    duration_ns = int(
        diagnostics.configuration.presentation.calibration_confirmation_seconds * 1_000_000_000
    )
    elapsed_ns = diagnostics.presented_at_ns - calibrated_at_ns
    return 0 <= elapsed_ns < duration_ns


def rejection_reason_label(reason: CalibrationRejectionReason) -> str:
    labels = {
        CalibrationRejectionReason.MOTION_OR_SCENE_INSTABILITY: "motion or scene instability",
        CalibrationRejectionReason.IMAGE_TOO_BLURRY: "image is too blurry",
        CalibrationRejectionReason.EXPOSURE_INSTABILITY: "exposure instability",
    }
    return labels[reason]
