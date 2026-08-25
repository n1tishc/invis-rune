from __future__ import annotations

import argparse
import sys
import threading
from collections.abc import Sequence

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
from magicians_eraser.live_io import CameraError, LatestFrameCamera, OpenCVCamera
from magicians_eraser.runtime import verify_runtime


def parse_camera_session_config(arguments: Sequence[str] | None = None) -> CameraSessionConfig:
    parser = argparse.ArgumentParser(description="Run the stable mirrored 720p camera session.")
    parser.add_argument("--camera", type=int, default=0, help="local webcam identifier")
    parser.add_argument("--width", type=int, choices=(1280,), default=1280)
    parser.add_argument("--height", type=int, choices=(720,), default=720)
    options = parser.parse_args(arguments)
    return CameraSessionConfig(
        camera_id=options.camera,
        width=options.width,
        height=options.height,
    )


class OpenCVCameraSessionDisplay:
    WINDOW_NAME = "Magician's Eraser | c: capture | r: reset | d: debug | q: quit"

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
        displayed = render_camera_frame(frame, diagnostics)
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
                f"display={diagnostics.dropped_display_frames}",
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
        if calibration_message := calibration_presentation_message(diagnostics):
            cv2.putText(
                displayed,
                calibration_message,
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
        camera = OpenCVCamera.open(
            configuration.camera_id,
            width=configuration.width,
            height=configuration.height,
        )
        source = LatestFrameCamera(camera)
        try:
            initial_frame = source.read(timeout_seconds=2.0)
            if initial_frame is None:
                raise CameraError("camera returned no frame within 2 seconds")
            display = OpenCVCameraSessionDisplay()
        except Exception:
            source.close()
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
        ).run(initial_frame=initial_frame)
    except (OSError, RuntimeError, ValueError) as error:
        print(f"Camera session failed: {error}", file=sys.stderr)
        return 2

    print(f"Displayed frames: {result.displayed_frames}")
    print(
        "Drops: "
        f"capture={result.dropped_capture_frames}, "
        f"processing={result.dropped_processing_frames}, "
        f"display={result.dropped_display_frames}"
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
) -> NDArray[np.uint8]:
    if calibration_confirmation_visible(diagnostics) and diagnostics.clean_plate is not None:
        return diagnostics.clean_plate.pixels.copy()
    return frame.frame.bgr.copy()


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
