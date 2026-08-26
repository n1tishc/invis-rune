from __future__ import annotations

import argparse
import sys
import threading
from collections.abc import Sequence
from pathlib import Path

import cv2
import numpy as np
from numpy.typing import NDArray

from magicians_eraser.assets import (
    DEFAULT_MANIFEST,
    DEFAULT_MODEL_DIRECTORY,
    load_backend,
    preflight_backend,
)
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
    write_camera_session_report,
)
from magicians_eraser.hand_observation import (
    HandObservation,
    MediaPipeHandObserver,
    ObservedHand,
)
from magicians_eraser.lasso import NormalizedPoint
from magicians_eraser.live_io import CameraError, LatestFrameCamera, OpenCVCamera
from magicians_eraser.recording import (
    PRIVATE_DEVELOPMENT_FIXTURE_DIRECTORY,
    _DevelopmentFixtureRecorder,
)
from magicians_eraser.runtime import verify_runtime
from magicians_eraser.target_acquisition import (
    TargetAcquisitionView,
    TargetMaskAcquisition,
)
from magicians_eraser.target_tracking import (
    TargetTracker,
    TargetTrackingPhase,
    TargetTrackingView,
)
from magicians_eraser.temporal import FramePacket, is_result_for_frame
from magicians_eraser.trackers.edgetam_live import EdgeTAMLiveSegmenter
from magicians_eraser.vanish import VanishPhase, VanishView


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
    parser.add_argument(
        "--inference-resolution",
        type=int,
        choices=(256, 512, 768, 1024),
        default=1024,
        help="tested EdgeTAM acquisition resolution",
    )
    parser.add_argument(
        "--report",
        type=Path,
        help="write one explicit numerical live-Vanish report; refuses to overwrite",
    )
    parser.add_argument(
        "--record-fixture",
        type=Path,
        help="explicitly record a private development fixture; refuses to overwrite",
    )
    options = parser.parse_args(arguments)
    fixture_directory = options.record_fixture
    if fixture_directory is not None and not fixture_directory.resolve().is_relative_to(
        PRIVATE_DEVELOPMENT_FIXTURE_DIRECTORY.resolve()
    ):
        parser.error("--record-fixture must be a new directory under local-recordings/")
    return CameraSessionConfig(
        camera_id=options.camera,
        width=options.width,
        height=options.height,
        hand_model_path=options.hand_model,
        tracker_inference_resolution=options.inference_resolution,
        report_path=options.report,
        fixture_recording_directory=fixture_directory,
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
                "stage p50/p95 "
                f"capture-to-display={diagnostics.stage_timings.capture_to_display_ms.p50:.1f}/"
                f"{diagnostics.stage_timings.capture_to_display_ms.p95:.1f} ms "
                f"inference={diagnostics.stage_timings.temporal_inference_ms.p50:.1f}/"
                f"{diagnostics.stage_timings.temporal_inference_ms.p95:.1f} ms "
                f"composition={diagnostics.stage_timings.composition_ms.p50:.1f}/"
                f"{diagnostics.stage_timings.composition_ms.p95:.1f} ms",
                f"drops capture={diagnostics.dropped_capture_frames} "
                f"processing={diagnostics.dropped_processing_frames} "
                f"display={diagnostics.dropped_display_frames} "
                f"tracking={diagnostics.dropped_tracking_frames} "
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
            if diagnostics.fixture_recording_directory is not None:
                lines.append(
                    "fixture recording=active "
                    f"directory={diagnostics.fixture_recording_directory.resolve()}"
                )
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
            acquisition = diagnostics.target_acquisition
            lines.append(
                f"acquisition={acquisition.phase.value} "
                f"frames={acquisition.evaluated_frames}/"
                f"{acquisition.configuration.stability_frame_count} "
                f"drops={acquisition.dropped_frames}"
            )
            lines.append(
                "mask thresholds "
                f"containment>={acquisition.configuration.minimum_lasso_containment:.2f} "
                f"area={acquisition.configuration.minimum_relative_area:.2f}-"
                f"{acquisition.configuration.maximum_relative_area:.2f} "
                f"hand<={acquisition.configuration.maximum_hand_overlap:.2f}"
            )
            if acquisition.stability is not None:
                lines.append(
                    f"mask stability iou={acquisition.stability.minimum_iou:.2f} "
                    f"centroid shift={acquisition.stability.maximum_centroid_shift:.3f}"
                )
            if acquisition.rejection_reasons:
                lines.append(
                    "mask rejected: "
                    + ", ".join(reason.value for reason in acquisition.rejection_reasons)
                )
            tracking = diagnostics.target_tracking
            result = tracking.result
            lines.append(
                f"tracking={tracking.phase.value} target={tracking.target_id or 'none'} "
                f"backend={tracking.configuration.backend_name} drops={tracking.dropped_frames}"
            )
            if result is not None:
                lines.append(
                    f"Target result frame={result.frame_id} score={result.backend_score} "
                    f"inference={result.inference_ms:.1f} ms"
                )
            if tracking.failure_reason is not None:
                lines.append(f"tracking rejected: {tracking.failure_reason.value}")
            vanish = diagnostics.vanish
            lines.append(
                f"vanish={vanish.phase.value} target={vanish.target_id or 'none'} "
                f"dissolve={vanish.dissolve_progress:.2f}"
            )
            lines.append(
                "vanish masks "
                f"raw={_mask_pixels(vanish.raw_mask)} "
                f"validated={_mask_pixels(vanish.validated_mask)} "
                f"expanded={_mask_pixels(vanish.expanded_mask)} "
                f"feathered={_mask_pixels(vanish.feathered_mask)} "
                f"composed={_mask_pixels(vanish.composed_mask)}"
            )
            lines.append(
                "vanish protection "
                f"hands={_mask_pixels(vanish.hand_protection_mask)} "
                f"vanish={_mask_pixels(vanish.protected_vanish_mask)}"
            )
            tracking_loss = vanish.configuration.tracking_loss
            lines.append(
                "tracking loss "
                f"grace={vanish.occlusion_grace_remaining_ms:.0f}/"
                f"{tracking_loss.occlusion_grace_ms:.0f} ms "
                f"area={tracking_loss.minimum_area_ratio:.2f}-"
                f"{tracking_loss.maximum_area_ratio:.2f} "
                f"motion<={tracking_loss.maximum_centroid_shift_fraction:.2f}"
            )
            if vanish.tracking_loss_reason is not None:
                lines.append(f"tracking lost: {vanish.tracking_loss_reason.value}")
            reveal = vanish.configuration.reveal
            lines.append(
                "reveal "
                f"duration={reveal.reveal_duration_ms:.0f} ms "
                f"cooldown={vanish.reveal_cooldown_remaining_ms:.0f}/"
                f"{reveal.post_vanish_cooldown_ms:.0f} ms "
                f"amplitude>={reveal.minimum_side_to_side_amplitude_px:.0f} px "
                f"reversals>={reveal.required_direction_reversals}"
            )
            for evidence in vanish.reveal_evidence:
                lines.append(
                    "reveal evidence "
                    f"hand={evidence.hand_id} open={evidence.open_palm} "
                    f"separated={evidence.separated_from_target} "
                    f"amplitude={evidence.side_to_side_amplitude_px:.0f} px "
                    f"reversals={evidence.direction_reversals} "
                    f"cooldown={evidence.cooldown_remaining_ms:.0f} ms"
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
            _draw_fixture_recording_indicator(displayed, diagnostics.fixture_recording_directory)
        presentation_message = (
            diagnostics.vanish.presentation_message
            or diagnostics.target_tracking.presentation_message
            or diagnostics.target_acquisition.presentation_message
            or diagnostics.lasso.presentation_message
            or calibration_presentation_message(diagnostics)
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
        backend = load_backend(DEFAULT_MANIFEST, "edgetam")
        if preflight_backend(
            backend,
            DEFAULT_MODEL_DIRECTORY,
            manifest_path=DEFAULT_MANIFEST,
        ):
            raise RuntimeError("EdgeTAM and hand assets failed preflight")
        hand_observer = MediaPipeHandObserver.open(
            configuration.hand_model_path,
            configuration.hand_observation,
        )
        try:
            segmenter = EdgeTAMLiveSegmenter.load(
                checkpoint_path=configuration.tracker_checkpoint_path,
                config_path=configuration.tracker_config_path,
                device=configuration.tracker_device,
                inference_resolution=configuration.tracker_inference_resolution,
            )
            target_acquisition = TargetMaskAcquisition(
                segmenter,
                configuration.target_acquisition,
            )
            target_tracking = TargetTracker(
                segmenter,
                configuration.target_tracking,
                close_segmenter=False,
            )
        except Exception:
            hand_observer.close()
            raise
        try:
            camera = OpenCVCamera.open(
                configuration.camera_id,
                width=configuration.width,
                height=configuration.height,
            )
        except Exception:
            target_acquisition.close()
            target_tracking.close()
            hand_observer.close()
            raise
        source = LatestFrameCamera(camera)
        fixture_recorder: _DevelopmentFixtureRecorder | None = None
        try:
            fixture_recorder = _create_fixture_recorder(configuration, source)
            initial_frame = source.read(timeout_seconds=2.0)
            if initial_frame is None:
                raise CameraError("camera returned no frame within 2 seconds")
            display = OpenCVCameraSessionDisplay()
        except Exception:
            if fixture_recorder is not None:
                fixture_recorder.abort()
            source.close()
            target_acquisition.close()
            target_tracking.close()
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
            target_acquisition=target_acquisition,
            target_tracking=target_tracking,
            _fixture_recorder=fixture_recorder,
        ).run(initial_frame=initial_frame)
    except (OSError, RuntimeError, ValueError) as error:
        print(f"Camera session failed: {error}", file=sys.stderr)
        return 2

    if configuration.report_path is not None:
        try:
            write_camera_session_report(result, configuration.report_path)
        except OSError as error:
            print(f"Camera session report failed: {error}", file=sys.stderr)
            return 2

    print(f"Displayed frames: {result.displayed_frames}")
    print(
        "Drops: "
        f"capture={result.dropped_capture_frames}, "
        f"processing={result.dropped_processing_frames}, "
        f"display={result.dropped_display_frames}, "
        f"tracking={result.dropped_tracking_frames}, "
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
    print(
        "Stage timing p95: "
        f"inference={result.stage_timings.temporal_inference_ms.p95:.1f} ms, "
        f"composition={result.stage_timings.composition_ms.p95:.1f} ms"
    )
    print(
        f"Displayed FPS: {result.displayed_fps:.1f}; "
        f"peak process memory: {result.peak_process_memory_bytes} bytes; "
        f"growth: {result.process_memory_growth_bytes} bytes"
    )
    if configuration.report_path is not None:
        print(f"Report: {configuration.report_path.resolve()}")
    if configuration.fixture_recording_directory is not None:
        print(f"Development fixture: {configuration.fixture_recording_directory.resolve()}")
    print(f"Session state: {result.session_state.value}")
    return 0


def _resolution(resolution: tuple[int, int]) -> str:
    return f"{resolution[0]}x{resolution[1]}"


def _create_fixture_recorder(
    configuration: CameraSessionConfig,
    source: LatestFrameCamera,
) -> _DevelopmentFixtureRecorder | None:
    directory = configuration.fixture_recording_directory
    if directory is None:
        return None
    return _DevelopmentFixtureRecorder(
        directory,
        session_metadata={
            "camera_id": configuration.camera_id,
            "requested_resolution": [configuration.width, configuration.height],
            "capture_resolution": list(source.capture_resolution),
            "canonical_resolution": list(source.canonical_resolution),
            "tracker_inference_resolution": configuration.tracker_inference_resolution,
        },
    )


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
    if diagnostics.vanish.phase is VanishPhase.IDLE:
        tracking_result = diagnostics.target_tracking.result
        if tracking_result is not None and is_result_for_frame(tracking_result, frame.frame):
            _blend_mask(rendered, tracking_result.mask, (0, 255, 0), 0.30)
        elif (
            diagnostics.target_tracking.phase is TargetTrackingPhase.IDLE
            and diagnostics.target_acquisition.accepted_mask is not None
        ):
            _blend_mask(rendered, diagnostics.target_acquisition.accepted_mask, (0, 255, 0), 0.30)
    if debug:
        _draw_acquisition_debug(rendered, diagnostics.target_acquisition)
        _draw_tracking_debug(rendered, diagnostics.target_tracking, frame.frame)
        _draw_vanish_debug(rendered, diagnostics.vanish)
    if debug and diagnostics.hand_debug_observation is not None:
        _draw_hand_debug_panel(rendered, diagnostics.hand_debug_observation)
    _draw_fixture_recording_indicator(rendered, diagnostics.fixture_recording_directory)
    return rendered


def fixture_recording_indicator(directory: Path | None) -> str | None:
    """Return the persistent audience-facing marker for an explicit private recording."""

    if directory is None:
        return None
    return "RECORDING DEVELOPMENT FIXTURE"


def _draw_fixture_recording_indicator(image: NDArray[np.uint8], directory: Path | None) -> None:
    indicator = fixture_recording_indicator(directory)
    if indicator is None:
        return
    cv2.rectangle(image, (12, 12), (500, 50), (0, 0, 180), -1)
    cv2.putText(
        image,
        indicator,
        (24, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )


def _draw_acquisition_debug(
    image: NDArray[np.uint8],
    acquisition: TargetAcquisitionView,
) -> None:
    prompt = acquisition.prompt
    if prompt is not None:
        _draw_mask_outline(image, prompt.allowed_region, (255, 180, 0))
        points = prompt.segmenter_prompt.points_xy.astype(np.int32)
        labels = prompt.segmenter_prompt.point_labels
        for point, label in zip(points, labels, strict=True):
            color = (0, 255, 0) if label == 1 else (0, 0, 255)
            cv2.circle(image, tuple(point), 5, color, -1, cv2.LINE_AA)
    if acquisition.candidate_mask is not None:
        _draw_mask_outline(image, acquisition.candidate_mask, (255, 0, 255))


def _draw_tracking_debug(
    image: NDArray[np.uint8],
    tracking: TargetTrackingView,
    frame: FramePacket,
) -> None:
    result = tracking.result
    if result is not None and is_result_for_frame(result, frame):
        _draw_mask_outline(image, result.mask, (0, 255, 0))


def _draw_vanish_debug(image: NDArray[np.uint8], vanish: VanishView) -> None:
    masks = (
        ("raw", vanish.raw_mask, (0, 220, 255)),
        ("validated", vanish.validated_mask, (255, 0, 255)),
        ("expanded", vanish.expanded_mask, (255, 255, 0)),
        ("feathered", vanish.feathered_mask, (255, 0, 0)),
        ("composed", vanish.composed_mask, (0, 255, 0)),
        ("hands", vanish.hand_protection_mask, (255, 128, 0)),
        ("protected vanish", vanish.protected_vanish_mask, (180, 0, 255)),
    )
    for _label, mask, color in masks:
        if mask is not None:
            _draw_mask_outline(image, mask, color)


def _mask_pixels(mask: NDArray[np.bool_] | None) -> int:
    return 0 if mask is None else int(np.count_nonzero(mask))


def _blend_mask(
    image: NDArray[np.uint8],
    mask: NDArray[np.bool_],
    color: tuple[int, int, int],
    alpha: float,
) -> None:
    overlay = image.copy()
    overlay[mask] = color
    cv2.addWeighted(overlay, alpha, image, 1.0 - alpha, 0.0, dst=image)
    _draw_mask_outline(image, mask, color)


def _draw_mask_outline(
    image: NDArray[np.uint8],
    mask: NDArray[np.bool_],
    color: tuple[int, int, int],
) -> None:
    contours, _ = cv2.findContours(
        mask.astype(np.uint8),
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )
    cv2.drawContours(image, contours, -1, color, 2, cv2.LINE_AA)


def _draw_lasso_trail(
    image: NDArray[np.uint8],
    points: tuple[NormalizedPoint, ...],
) -> None:
    if not points:
        return
    height, width = image.shape[:2]
    pixels = np.array(
        [point.to_pixel((width, height)) for point in points],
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
