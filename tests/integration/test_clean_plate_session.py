from __future__ import annotations

import threading
import unittest
from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

from magicians_eraser.calibration import (
    CalibrationConfig,
    CalibrationPhase,
    CalibrationRejectionReason,
    CalibrationView,
    CleanPlateCalibration,
    CleanPlateCaptured,
    CleanPlateCaptureRejected,
    CleanPlateValidationResult,
    CleanPlateValidator,
    SessionState,
)
from magicians_eraser.camera_session import (
    CameraCommand,
    CameraSession,
    CameraSessionConfig,
    DisplayDiagnostics,
    PresentationConfig,
    ProcessedFrame,
)
from magicians_eraser.camera_session_cli import (
    calibration_presentation_message,
    render_camera_frame,
)
from magicians_eraser.temporal import FramePacket


class CleanPlateSessionTests(unittest.TestCase):
    def test_capture_accepts_a_stable_burst_and_freezes_the_clean_plate(self) -> None:
        calibration = CalibrationConfig(
            burst_size=3,
            maximum_motion_score=3.0,
            minimum_sharpness_score=0.0,
            maximum_exposure_range=3.0,
        )
        source = _RepeatingSource(
            (
                _frame(0, 10),
                _frame(1, 12),
                _frame(2, 11),
                *(_frame(index, 220) for index in range(3, 30)),
            )
        )
        display = _CalibrationDisplay()

        result = CameraSession(
            configuration=CameraSessionConfig(
                calibration=calibration,
                handoff_poll_seconds=0.001,
            ),
            source=source,
            processor=_IdentityProcessor(),
            display=display,
        ).run()

        self.assertEqual(result.session_state, SessionState.READY)
        self.assertTrue(result.target_selection_available)
        assert result.clean_plate is not None
        self.assertTrue(np.all(result.clean_plate.pixels == 11))
        self.assertFalse(result.clean_plate.pixels.flags.writeable)
        self.assertEqual(sum(isinstance(event, CleanPlateCaptured) for event in result.events), 1)
        self.assertTrue(any(view.phase is CalibrationPhase.CAPTURING for view in display.views))
        self.assertTrue(any(view.phase is CalibrationPhase.CALIBRATED for view in display.views))
        self.assertTrue(
            any(
                calibration_presentation_message(diagnostics) == "Calibrated"
                for diagnostics in display.diagnostics
            )
        )
        self.assertTrue(any(np.all(rendered == 11) for rendered in display.rendered_frames))

    def test_capture_rejects_an_unstable_burst_with_visible_retry_feedback(self) -> None:
        calibration = CalibrationConfig(
            burst_size=3,
            maximum_motion_score=5.0,
            minimum_sharpness_score=0.0,
            maximum_exposure_range=255.0,
        )
        source = _RepeatingSource(
            tuple(_frame(index, 0 if index % 2 == 0 else 255) for index in range(30))
        )
        display = _CalibrationDisplay(toggle_debug=True, quit_on_rejection=True)

        result = CameraSession(
            configuration=CameraSessionConfig(
                calibration=calibration,
                handoff_poll_seconds=0.001,
            ),
            source=source,
            processor=_IdentityProcessor(),
            display=display,
        ).run()

        self.assertEqual(result.session_state, SessionState.CALIBRATING)
        self.assertFalse(result.target_selection_available)
        self.assertIsNone(result.clean_plate)
        rejected = [
            event for event in result.events if isinstance(event, CleanPlateCaptureRejected)
        ]
        self.assertEqual(len(rejected), 1)
        self.assertIn(CalibrationRejectionReason.MOTION_OR_SCENE_INSTABILITY, rejected[0].reasons)
        rejection_views = [
            view for view in display.views if view.phase is CalibrationPhase.REJECTED
        ]
        self.assertTrue(rejection_views)
        rejection_diagnostics = next(
            diagnostics
            for diagnostics in reversed(display.diagnostics)
            if diagnostics.calibration.phase is CalibrationPhase.REJECTED
        )
        self.assertIn("Retry", calibration_presentation_message(rejection_diagnostics) or "")
        self.assertIn(
            CalibrationRejectionReason.MOTION_OR_SCENE_INSTABILITY,
            rejection_views[-1].rejection_reasons,
        )
        self.assertTrue(display.debug_states[-1])
        self.assertIsNotNone(rejection_views[-1].measurements)

    def test_display_keeps_polling_while_the_burst_is_validated(self) -> None:
        configuration = CalibrationConfig(
            burst_size=3,
            maximum_motion_score=3.0,
            minimum_sharpness_score=0.0,
            maximum_exposure_range=3.0,
        )
        validation_started = threading.Event()
        release_validation = threading.Event()
        validator = _GatedValidator(configuration, validation_started, release_validation)
        calibration = CleanPlateCalibration(configuration, validator=validator)
        display = _ResponsiveCalibrationDisplay(validation_started, release_validation)

        result = CameraSession(
            configuration=CameraSessionConfig(
                calibration=configuration,
                handoff_poll_seconds=0.001,
            ),
            source=_RepeatingSource(tuple(_frame(index, 10) for index in range(8))),
            processor=_IdentityProcessor(),
            display=display,
            calibration=calibration,
        ).run()

        self.assertEqual(result.session_state, SessionState.READY)
        self.assertGreaterEqual(display.polls_during_validation, 4)

    def test_accepted_plate_confirmation_expires_back_to_the_live_view(self) -> None:
        configuration = CalibrationConfig(
            burst_size=3,
            maximum_motion_score=3.0,
            minimum_sharpness_score=0.0,
            maximum_exposure_range=3.0,
        )
        clock = _ManualClock(5_000_000_000)
        calibration = CleanPlateCalibration(configuration, clock=clock)
        display = _ExpiringConfirmationDisplay(clock)

        CameraSession(
            configuration=CameraSessionConfig(
                calibration=configuration,
                presentation=PresentationConfig(calibration_confirmation_seconds=1.0),
                handoff_poll_seconds=0.001,
            ),
            source=_RepeatingSource(tuple(_frame(index, 10 + index) for index in range(8))),
            processor=_IdentityProcessor(),
            display=display,
            clock=clock,
            calibration=calibration,
        ).run()

        confirmation_diagnostics = [
            diagnostics
            for diagnostics in display.diagnostics
            if diagnostics.calibration.phase is CalibrationPhase.CALIBRATED
        ]
        self.assertEqual(
            calibration_presentation_message(confirmation_diagnostics[0]), "Calibrated"
        )
        self.assertIsNone(calibration_presentation_message(confirmation_diagnostics[-1]))


def _frame(frame_id: int, value: int) -> FramePacket:
    return FramePacket(
        frame_id=frame_id,
        captured_at_ns=1_000_000_000 + frame_id * 10_000_000,
        bgr=np.full((6, 8, 3), value, dtype=np.uint8),
    )


class _RepeatingSource:
    capture_resolution = (1280, 720)
    canonical_resolution = (1280, 720)
    dropped_capture_frames = 0

    def __init__(self, frames: Sequence[FramePacket]) -> None:
        self._frames = iter(frames)
        self._last = frames[-1]
        self.closed = False

    def read(self, timeout_seconds: float | None = None) -> FramePacket | None:
        del timeout_seconds
        return next(self._frames, self._last)

    def close(self) -> None:
        self.closed = True


class _IdentityProcessor:
    def process(self, frame: FramePacket) -> FramePacket:
        return frame

    def request_stop(self) -> None:
        pass

    def close(self) -> None:
        pass


class _CalibrationDisplay:
    def __init__(self, *, toggle_debug: bool = False, quit_on_rejection: bool = False) -> None:
        self.views: list[CalibrationView] = []
        self.diagnostics: list[DisplayDiagnostics] = []
        self.rendered_frames: list[NDArray[np.uint8]] = []
        self.debug_states: list[bool] = []
        self._capture_requested = False
        self._toggle_debug = toggle_debug
        self._debug_toggled = False
        self._quit_on_rejection = quit_on_rejection
        self._terminal_phase: CalibrationPhase | None = None

    def show(
        self,
        frame: ProcessedFrame,
        diagnostics: DisplayDiagnostics,
        *,
        debug: bool,
    ) -> None:
        self.views.append(diagnostics.calibration)
        self.diagnostics.append(diagnostics)
        self.rendered_frames.append(render_camera_frame(frame, diagnostics))
        self.debug_states.append(debug)
        if diagnostics.calibration.phase is CalibrationPhase.CALIBRATED:
            self._terminal_phase = diagnostics.calibration.phase
        if self._quit_on_rejection and diagnostics.calibration.phase is CalibrationPhase.REJECTED:
            self._terminal_phase = diagnostics.calibration.phase

    def poll(self) -> CameraCommand:
        if not self._capture_requested:
            self._capture_requested = True
            return CameraCommand.CAPTURE_CLEAN_PLATE
        if self._toggle_debug and not self._debug_toggled:
            self._debug_toggled = True
            return CameraCommand.TOGGLE_DEBUG
        if self._terminal_phase is not None:
            return CameraCommand.QUIT
        return CameraCommand.CONTINUE

    def close(self) -> None:
        pass


class _ResponsiveCalibrationDisplay(_CalibrationDisplay):
    def __init__(
        self,
        validation_started: threading.Event,
        release_validation: threading.Event,
    ) -> None:
        super().__init__()
        self._validation_started = validation_started
        self._release_validation = release_validation
        self.polls_during_validation = 0

    def poll(self) -> CameraCommand:
        command = super().poll()
        if self._validation_started.is_set() and not self._release_validation.is_set():
            self.polls_during_validation += 1
            if self.polls_during_validation == 4:
                self._release_validation.set()
        return command


class _ExpiringConfirmationDisplay(_CalibrationDisplay):
    def __init__(self, clock: _ManualClock) -> None:
        super().__init__()
        self._clock = clock
        self._saw_confirmation = False

    def show(
        self,
        frame: ProcessedFrame,
        diagnostics: DisplayDiagnostics,
        *,
        debug: bool,
    ) -> None:
        self.views.append(diagnostics.calibration)
        self.diagnostics.append(diagnostics)
        self.rendered_frames.append(render_camera_frame(frame, diagnostics))
        self.debug_states.append(debug)
        if (
            calibration_presentation_message(diagnostics) == "Calibrated"
            and not self._saw_confirmation
        ):
            self._saw_confirmation = True
            self._clock.advance(1_100_000_000)
        elif (
            diagnostics.calibration.phase is CalibrationPhase.CALIBRATED
            and calibration_presentation_message(diagnostics) is None
        ):
            self._terminal_phase = diagnostics.calibration.phase


class _GatedValidator(CleanPlateValidator):
    def __init__(
        self,
        configuration: CalibrationConfig,
        started: threading.Event,
        release: threading.Event,
    ) -> None:
        super().__init__(configuration)
        self._started = started
        self._release = release

    def validate(self, frames: tuple[NDArray[np.uint8], ...]) -> CleanPlateValidationResult:
        self._started.set()
        self._release.wait(timeout=1.0)
        return super().validate(frames)


class _ManualClock:
    def __init__(self, initial_ns: int) -> None:
        self._now_ns = initial_ns
        self._lock = threading.Lock()

    def __call__(self) -> int:
        with self._lock:
            return self._now_ns

    def advance(self, duration_ns: int) -> None:
        with self._lock:
            self._now_ns += duration_ns


if __name__ == "__main__":
    unittest.main()
