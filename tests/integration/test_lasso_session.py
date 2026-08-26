from __future__ import annotations

import unittest
from collections.abc import Sequence
from unittest.mock import patch

import numpy as np

from magicians_eraser.calibration import CalibrationConfig, CleanPlateCalibration
from magicians_eraser.camera_session import (
    CameraCommand,
    CameraSession,
    CameraSessionConfig,
    DisplayDiagnostics,
    IdentityFrameProcessor,
    ProcessedFrame,
)
from magicians_eraser.camera_session_cli import OpenCVCameraSessionDisplay, render_camera_frame
from magicians_eraser.hand_observation import (
    Handedness,
    HandIdentity,
    HandObservation,
    NormalizedLandmark,
    ObservedHand,
)
from magicians_eraser.lasso import (
    LassoCancellationReason,
    LassoCancelled,
    LassoCompleted,
    LassoConfig,
    LassoRejected,
    LassoRejectionReason,
    LassoStarted,
)
from magicians_eraser.temporal import FramePacket


class LassoCoordinatorTests(unittest.TestCase):
    def test_pinch_cannot_start_a_lasso_before_the_session_is_ready(self) -> None:
        owner = HandIdentity(1)
        display = _LassoDisplay(quit_after=1)
        result = CameraSession(
            configuration=CameraSessionConfig(handoff_poll_seconds=0.001),
            source=_PacedSource((_frame(0),), display),
            processor=IdentityFrameProcessor(),
            display=display,
            hand_observer=_ScriptedHandObserver({0: (_hand(owner, 0.2, 0.2, pinching=True),)}),
        ).run()

        self.assertEqual(result.lasso_events, ())
        self.assertFalse(display.diagnostics[-1].lasso.sampled_points)

    def test_escape_key_maps_to_lasso_cancellation(self) -> None:
        with (
            patch("magicians_eraser.camera_session_cli.cv2.namedWindow"),
            patch("magicians_eraser.camera_session_cli.cv2.waitKey", return_value=27),
        ):
            display = OpenCVCameraSessionDisplay()
            self.assertIs(display.poll(), CameraCommand.CANCEL_LASSO)

    def test_ready_session_draws_and_completes_a_controlling_hand_lasso(self) -> None:
        frames = tuple(_frame(frame_id) for frame_id in range(4))
        owner = HandIdentity(1)
        other = HandIdentity(2)
        observer = _ScriptedHandObserver(
            {
                0: (_hand(owner, 0.2, 0.2, pinching=True),),
                1: (
                    _hand(owner, 0.8, 0.2, pinching=True),
                    _hand(other, 0.5, 0.5, pinching=True),
                ),
                2: (
                    _hand(owner, 0.8, 0.8, pinching=True),
                    _hand(other, 0.5, 0.5, pinching=False),
                ),
                3: (_hand(owner, 0.2, 0.8, pinching=False),),
            }
        )
        display = _LassoDisplay(quit_after=4)
        source = _PacedSource(frames, display)

        result = CameraSession(
            configuration=CameraSessionConfig(
                handoff_poll_seconds=0.001,
                lasso=LassoConfig(
                    sample_distance=0.05,
                    minimum_duration_ms=20.0,
                    minimum_path_length=0.5,
                    minimum_area=0.05,
                ),
            ),
            source=source,
            processor=IdentityFrameProcessor(),
            display=display,
            calibration=_ready_calibration(),
            hand_observer=observer,
        ).run()

        self.assertEqual(sum(isinstance(event, LassoStarted) for event in result.lasso_events), 1)
        self.assertEqual(sum(isinstance(event, LassoCompleted) for event in result.lasso_events), 1)
        completed = next(
            event for event in result.lasso_events if isinstance(event, LassoCompleted)
        )
        self.assertEqual(completed.candidate.controlling_hand, owner)
        self.assertTrue(any(item.lasso.sampled_points for item in display.diagnostics))
        self.assertTrue(any(rendered.any() for rendered in display.rendered_frames[:-1]))

    def test_invalid_lasso_reports_retry_feedback_without_a_candidate(self) -> None:
        owner = HandIdentity(1)
        display = _LassoDisplay(quit_after=4)
        result = CameraSession(
            configuration=CameraSessionConfig(
                handoff_poll_seconds=0.001,
                lasso=LassoConfig(
                    sample_distance=0.05,
                    minimum_duration_ms=500.0,
                    minimum_path_length=0.2,
                    minimum_area=0.01,
                ),
            ),
            source=_PacedSource(tuple(_frame(index) for index in range(4)), display),
            processor=IdentityFrameProcessor(),
            display=display,
            calibration=_ready_calibration(),
            hand_observer=_ScriptedHandObserver(
                {
                    0: (_hand(owner, 0.2, 0.2, pinching=True),),
                    1: (_hand(owner, 0.8, 0.2, pinching=True),),
                    2: (_hand(owner, 0.8, 0.8, pinching=True),),
                    3: (_hand(owner, 0.2, 0.8, pinching=False),),
                }
            ),
        ).run()

        rejected = [event for event in result.lasso_events if isinstance(event, LassoRejected)]
        self.assertEqual(rejected[-1].reason, LassoRejectionReason.TOO_BRIEF)
        self.assertFalse(any(isinstance(event, LassoCompleted) for event in result.lasso_events))
        self.assertIn("Retry", display.diagnostics[-1].lasso.presentation_message or "")

    def test_escape_discards_the_active_lasso(self) -> None:
        owner = HandIdentity(1)
        display = _EscapeDisplay()
        result = CameraSession(
            configuration=CameraSessionConfig(handoff_poll_seconds=0.001),
            source=_PacedSource(tuple(_frame(index) for index in range(2)), display),
            processor=IdentityFrameProcessor(),
            display=display,
            calibration=_ready_calibration(),
            hand_observer=_ScriptedHandObserver(
                {
                    0: (_hand(owner, 0.2, 0.2, pinching=True),),
                    1: (_hand(owner, 0.4, 0.2, pinching=True),),
                }
            ),
        ).run()

        cancelled = [event for event in result.lasso_events if isinstance(event, LassoCancelled)]
        self.assertEqual(cancelled[-1].reason, LassoCancellationReason.ESCAPE)
        self.assertFalse(any(isinstance(event, LassoCompleted) for event in result.lasso_events))

    def test_controlling_hand_loss_cancels_instead_of_completing(self) -> None:
        owner = HandIdentity(1)
        display = _LassoDisplay(quit_after=2)
        result = CameraSession(
            configuration=CameraSessionConfig(handoff_poll_seconds=0.001),
            source=_PacedSource(tuple(_frame(index) for index in range(2)), display),
            processor=IdentityFrameProcessor(),
            display=display,
            calibration=_ready_calibration(),
            hand_observer=_ScriptedHandObserver(
                {0: (_hand(owner, 0.2, 0.2, pinching=True),), 1: ()}
            ),
        ).run()

        cancelled = [event for event in result.lasso_events if isinstance(event, LassoCancelled)]
        self.assertEqual(
            cancelled[-1].reason,
            LassoCancellationReason.CONTROLLING_HAND_LOST,
        )
        self.assertFalse(any(isinstance(event, LassoCompleted) for event in result.lasso_events))


def _ready_calibration() -> CleanPlateCalibration:
    configuration = CalibrationConfig(
        burst_size=3,
        maximum_motion_score=1.0,
        minimum_sharpness_score=0.0,
        maximum_exposure_range=1.0,
    )
    calibration = CleanPlateCalibration(configuration)
    calibration.request_capture()
    for frame_id in range(3):
        calibration.observe(_frame(frame_id))
    calibration.close()
    return calibration


def _frame(frame_id: int) -> FramePacket:
    return FramePacket(
        frame_id=frame_id,
        captured_at_ns=1_000_000_000 + frame_id * 100_000_000,
        bgr=np.zeros((720, 1280, 3), dtype=np.uint8),
    )


def _hand(
    hand_id: HandIdentity,
    x: float,
    y: float,
    *,
    pinching: bool,
) -> ObservedHand:
    landmarks = [NormalizedLandmark(x, y, 0.0) for _ in range(21)]
    landmarks[8] = NormalizedLandmark(x, y, 0.0)
    return ObservedHand(
        hand_id=hand_id,
        handedness=Handedness.LEFT,
        handedness_score=0.99,
        landmarks=tuple(landmarks),
        pinch_ratio=0.2 if pinching else 0.8,
        pinching=pinching,
        open_palm=False,
    )


class _ScriptedHandObserver:
    def __init__(self, hands_by_frame: dict[int, tuple[ObservedHand, ...]]) -> None:
        self._hands_by_frame = hands_by_frame
        self.latest: HandObservation | None = None

    def submit(self, frame: FramePacket) -> None:
        self.latest = HandObservation(
            source_frame_id=frame.frame_id,
            source_captured_at_ns=frame.captured_at_ns,
            observed_at_ns=frame.captured_at_ns + 1_000_000,
            hands=self._hands_by_frame.get(frame.frame_id, ()),
        )

    def observation_for(self, frame_id: int) -> HandObservation | None:
        if self.latest is not None and self.latest.source_frame_id == frame_id:
            return self.latest
        return None

    @property
    def dropped_frames(self) -> int:
        return 0

    def raise_if_failed(self) -> None:
        pass

    def close(self) -> None:
        pass


class _PacedSource:
    capture_resolution = (1280, 720)
    canonical_resolution = (1280, 720)
    dropped_capture_frames = 0

    def __init__(self, frames: Sequence[FramePacket], display: _LassoDisplay) -> None:
        self._frames = iter(frames)
        self._display = display
        self._submitted = 0

    def read(self, timeout_seconds: float | None = None) -> FramePacket | None:
        del timeout_seconds
        if self._submitted > len(self._display.diagnostics):
            return None
        frame = next(self._frames, None)
        if frame is not None:
            self._submitted += 1
        return frame

    def close(self) -> None:
        pass


class _LassoDisplay:
    def __init__(self, *, quit_after: int) -> None:
        self._quit_after = quit_after
        self.diagnostics: list[DisplayDiagnostics] = []
        self.rendered_frames: list[np.ndarray[tuple[int, ...], np.dtype[np.uint8]]] = []

    def show(
        self,
        frame: ProcessedFrame,
        diagnostics: DisplayDiagnostics,
        *,
        debug: bool,
    ) -> None:
        self.diagnostics.append(diagnostics)
        self.rendered_frames.append(render_camera_frame(frame, diagnostics, debug=debug))

    def poll(self) -> CameraCommand:
        if len(self.diagnostics) >= self._quit_after:
            return CameraCommand.QUIT
        return CameraCommand.CONTINUE

    def close(self) -> None:
        pass


class _EscapeDisplay(_LassoDisplay):
    def __init__(self) -> None:
        super().__init__(quit_after=2)
        self._cancelled = False

    def poll(self) -> CameraCommand:
        if len(self.diagnostics) == 1 and not self._cancelled:
            self._cancelled = True
            return CameraCommand.CANCEL_LASSO
        return super().poll()


if __name__ == "__main__":
    unittest.main()
