from __future__ import annotations

import threading
import unittest
from collections.abc import Sequence

import numpy as np

from magicians_eraser.camera_session import (
    CameraCommand,
    CameraSession,
    CameraSessionConfig,
    DisplayDiagnostics,
    IdentityFrameProcessor,
    ProcessedFrame,
)
from magicians_eraser.camera_session_cli import render_camera_frame
from magicians_eraser.hand_observation import (
    DetectedHand,
    Handedness,
    HandObservation,
    HandObservationConfig,
    HandObservationTracker,
    MediaPipeHandObserver,
    NormalizedLandmark,
)
from magicians_eraser.temporal import FramePacket


class HandObservationTrackerTests(unittest.TestCase):
    def test_two_hand_identity_survives_detection_order_changes(self) -> None:
        tracker = HandObservationTracker(HandObservationConfig(stable_frames=1))

        first = tracker.observe(
            source_frame_id=10,
            source_captured_at_ns=1_000_000_000,
            observed_at_ns=1_008_000_000,
            detections=(
                _hand(Handedness.LEFT, wrist_x=0.2, scale=0.2, pinch_ratio=0.8),
                _hand(Handedness.RIGHT, wrist_x=0.8, scale=0.2, pinch_ratio=0.8),
            ),
        )
        second = tracker.observe(
            source_frame_id=11,
            source_captured_at_ns=1_033_000_000,
            observed_at_ns=1_042_000_000,
            detections=(
                _hand(Handedness.RIGHT, wrist_x=0.78, scale=0.2, pinch_ratio=0.8),
                _hand(Handedness.LEFT, wrist_x=0.22, scale=0.2, pinch_ratio=0.8),
            ),
        )

        self.assertEqual(first.source_frame_id, 10)
        self.assertEqual(first.source_captured_at_ns, 1_000_000_000)
        self.assertEqual(first.observed_at_ns, 1_008_000_000)
        self.assertEqual(first.callback_ms, 8.0)
        first_ids = {hand.handedness: hand.hand_id for hand in first.hands}
        second_ids = {hand.handedness: hand.hand_id for hand in second.hands}
        self.assertEqual(first_ids, second_ids)
        self.assertEqual(len(set(first_ids.values())), 2)
        self.assertEqual(len(second.hands[0].landmarks), 21)

    def test_pinch_hysteresis_is_invariant_to_apparent_hand_scale(self) -> None:
        tracker = HandObservationTracker(
            HandObservationConfig(
                pinch_on_ratio=0.30,
                pinch_off_ratio=0.50,
                stable_frames=2,
            )
        )

        ratios_and_scales = ((0.2, 0.12), (0.2, 0.30), (0.4, 0.18), (0.6, 0.25), (0.6, 0.10))
        states: list[bool] = []
        measured_ratios: list[float] = []
        for frame_id, (ratio, scale) in enumerate(ratios_and_scales):
            observation = tracker.observe(
                source_frame_id=frame_id,
                source_captured_at_ns=frame_id * 10_000_000,
                observed_at_ns=frame_id * 10_000_000 + 2_000_000,
                detections=(_hand(Handedness.LEFT, 0.5, scale, ratio),),
            )
            states.append(observation.hands[0].pinching)
            measured_ratios.append(observation.hands[0].pinch_ratio)

        self.assertEqual(states, [False, True, True, True, False])
        for measured, expected in zip(measured_ratios, (0.2, 0.2, 0.4, 0.6, 0.6), strict=True):
            self.assertAlmostEqual(measured, expected)

    def test_open_palm_is_classified_without_triggering_an_action(self) -> None:
        tracker = HandObservationTracker(HandObservationConfig(stable_frames=1))

        observation = tracker.observe(
            source_frame_id=1,
            source_captured_at_ns=10,
            observed_at_ns=20,
            detections=(_hand(Handedness.RIGHT, 0.5, 0.2, 0.8, open_palm=True),),
        )

        self.assertTrue(observation.hands[0].open_palm)

    def test_hand_loss_ends_identity_and_stale_callbacks_are_ignored(self) -> None:
        tracker = HandObservationTracker(HandObservationConfig(stable_frames=1))
        visible = tracker.observe(
            source_frame_id=10,
            source_captured_at_ns=100,
            observed_at_ns=110,
            detections=(_hand(Handedness.LEFT, 0.5, 0.2, 0.2),),
        )
        lost = tracker.observe(
            source_frame_id=12,
            source_captured_at_ns=120,
            observed_at_ns=130,
            detections=(),
        )
        stale = tracker.observe(
            source_frame_id=11,
            source_captured_at_ns=110,
            observed_at_ns=150,
            detections=(_hand(Handedness.LEFT, 0.5, 0.2, 0.2),),
        )
        returned = tracker.observe(
            source_frame_id=13,
            source_captured_at_ns=130,
            observed_at_ns=140,
            detections=(_hand(Handedness.LEFT, 0.5, 0.2, 0.2),),
        )

        self.assertEqual(lost.hands, ())
        self.assertIs(stale, lost)
        self.assertNotEqual(visible.hands[0].hand_id, returned.hands[0].hand_id)


class HandObservationCoordinatorTests(unittest.TestCase):
    def test_camera_submits_frames_and_exposes_observations_without_changing_presentation(
        self,
    ) -> None:
        frames = tuple(_frame(index) for index in range(6))
        observer = _ScriptedObserver()
        display = _ObservationDisplay()

        result = CameraSession(
            configuration=CameraSessionConfig(handoff_poll_seconds=0.001),
            source=_PacedSource(frames, display),
            processor=IdentityFrameProcessor(),
            display=display,
            hand_observer=observer,
        ).run()

        self.assertGreaterEqual(len(observer.submitted_frame_ids), 1)
        self.assertTrue(observer.closed)
        self.assertIsNotNone(result.hand_observation)
        self.assertTrue(display.diagnostics)
        self.assertTrue(all(not debug for debug in display.debug_states))
        self.assertTrue(any(item.hand_observation is not None for item in display.diagnostics))
        self.assertTrue(all(not rendered.any() for rendered in display.rendered_frames))
        debug_render = render_camera_frame(
            display.processed_frames[-1],
            display.diagnostics[-1],
            debug=True,
        )
        self.assertTrue(debug_render.any())

    def test_stale_hand_observation_is_not_applied_to_a_newer_display_frame(self) -> None:
        observer = _StaleObserver()
        display = _ObservationDisplay(quit_after=2)
        source = _PacedSource(tuple(_frame(index) for index in range(2)), display)

        CameraSession(
            configuration=CameraSessionConfig(handoff_poll_seconds=0.001),
            source=source,
            processor=IdentityFrameProcessor(),
            display=display,
            hand_observer=observer,
        ).run()

        observations = [item.hand_observation for item in display.diagnostics]
        self.assertIsNotNone(observations[0])
        self.assertIsNone(observations[1])
        delayed_debug_observation = display.diagnostics[1].hand_debug_observation
        self.assertIsNotNone(delayed_debug_observation)
        assert delayed_debug_observation is not None
        self.assertEqual(delayed_debug_observation.source_frame_id, 0)
        self.assertTrue(
            render_camera_frame(
                display.processed_frames[1],
                display.diagnostics[1],
                debug=True,
            ).any()
        )

    def test_scripted_camera_observes_two_hands_hysteresis_scale_loss_and_stale_results(
        self,
    ) -> None:
        display = _ObservationDisplay(quit_after=4)
        observer = _ScenarioObserver()

        CameraSession(
            configuration=CameraSessionConfig(handoff_poll_seconds=0.001),
            source=_PacedSource(tuple(_frame(index) for index in range(4)), display),
            processor=IdentityFrameProcessor(),
            display=display,
            hand_observer=observer,
        ).run()

        observations = [item.hand_observation for item in display.diagnostics]
        self.assertTrue(all(item is not None for item in observations))
        first, second, lost, returned = observations
        assert first is not None and second is not None
        assert lost is not None and returned is not None
        first_ids = {hand.handedness: hand.hand_id for hand in first.hands}
        second_ids = {hand.handedness: hand.hand_id for hand in second.hands}
        self.assertEqual(first_ids, second_ids)
        self.assertTrue(all(hand.pinching for hand in second.hands))
        self.assertTrue(any(hand.open_palm for hand in second.hands))
        self.assertTrue(all(abs(hand.pinch_ratio - 0.2) < 1e-6 for hand in second.hands))
        self.assertEqual(lost.hands, ())
        self.assertEqual(returned.source_frame_id, 3)
        self.assertNotIn(returned.hands[0].hand_id, first_ids.values())

    def test_hand_submission_uses_a_capacity_one_latest_frame_handoff(self) -> None:
        started = threading.Event()
        release = threading.Event()
        landmarker = _BlockingLandmarker(started, release)
        observer = MediaPipeHandObserver(landmarker, lambda image: image)

        observer.submit(_frame(0))
        self.assertTrue(started.wait(timeout=1.0))
        for frame_id in range(1, 6):
            observer.submit(_frame(frame_id))
        self.assertGreaterEqual(observer.dropped_frames, 3)

        release.set()
        observer.close()
        self.assertTrue(landmarker.closed)
        self.assertFalse(
            any(thread.name == "hand-observation-submitter" for thread in threading.enumerate())
        )


def _frame(frame_id: int) -> FramePacket:
    return FramePacket(
        frame_id=frame_id,
        captured_at_ns=1_000_000_000 + frame_id * 10_000_000,
        bgr=np.zeros((6, 8, 3), dtype=np.uint8),
    )


class _Source:
    capture_resolution = (1280, 720)
    canonical_resolution = (1280, 720)
    dropped_capture_frames = 0

    def __init__(self, frames: Sequence[FramePacket]) -> None:
        self._frames = iter(frames)

    def read(self, timeout_seconds: float | None = None) -> FramePacket | None:
        del timeout_seconds
        return next(self._frames, None)

    def close(self) -> None:
        pass


class _ScriptedObserver:
    def __init__(self) -> None:
        self.submitted_frame_ids: list[int] = []
        self.latest: HandObservation | None = None
        self.closed = False
        self._tracker = HandObservationTracker(HandObservationConfig(stable_frames=1))

    def submit(self, frame: FramePacket) -> None:
        self.submitted_frame_ids.append(frame.frame_id)
        self.latest = self._tracker.observe(
            source_frame_id=frame.frame_id,
            source_captured_at_ns=frame.captured_at_ns,
            observed_at_ns=frame.captured_at_ns + 1_000_000,
            detections=(_hand(Handedness.LEFT, 0.5, 0.2, 0.2),),
        )

    def raise_if_failed(self) -> None:
        pass

    @property
    def dropped_frames(self) -> int:
        return 0

    def observation_for(self, frame_id: int) -> HandObservation | None:
        if self.latest is not None and self.latest.source_frame_id == frame_id:
            return self.latest
        return None

    def close(self) -> None:
        self.closed = True


class _StaleObserver(_ScriptedObserver):
    def submit(self, frame: FramePacket) -> None:
        if self.latest is None:
            super().submit(frame)


class _ScenarioObserver(_ScriptedObserver):
    def __init__(self) -> None:
        super().__init__()
        self._tracker = HandObservationTracker(HandObservationConfig(stable_frames=2))

    def submit(self, frame: FramePacket) -> None:
        scenarios = {
            0: (
                _hand(Handedness.LEFT, 0.2, 0.10, 0.2),
                _hand(Handedness.RIGHT, 0.8, 0.20, 0.2),
            ),
            1: (
                _hand(Handedness.RIGHT, 0.78, 0.30, 0.2, open_palm=True),
                _hand(Handedness.LEFT, 0.22, 0.15, 0.2),
            ),
            2: (),
            3: (_hand(Handedness.LEFT, 0.3, 0.20, 0.8),),
        }
        self.latest = self._tracker.observe(
            source_frame_id=frame.frame_id,
            source_captured_at_ns=frame.captured_at_ns,
            observed_at_ns=frame.captured_at_ns + 1_000_000,
            detections=scenarios[frame.frame_id],
        )
        if frame.frame_id == 3:
            self.latest = self._tracker.observe(
                source_frame_id=2,
                source_captured_at_ns=frame.captured_at_ns - 10_000_000,
                observed_at_ns=frame.captured_at_ns + 2_000_000,
                detections=(_hand(Handedness.RIGHT, 0.9, 0.2, 0.2),),
            )


class _BlockingLandmarker:
    def __init__(self, started: threading.Event, release: threading.Event) -> None:
        self._started = started
        self._release = release
        self.closed = False

    def detect_async(self, image: object, timestamp_ms: int) -> None:
        del image, timestamp_ms
        self._started.set()
        self._release.wait(timeout=1.0)

    def close(self) -> None:
        self.closed = True


class _ObservationDisplay:
    def __init__(self, *, quit_after: int = 1) -> None:
        self.diagnostics: list[DisplayDiagnostics] = []
        self.debug_states: list[bool] = []
        self.processed_frames: list[ProcessedFrame] = []
        self.rendered_frames: list[np.ndarray[tuple[int, ...], np.dtype[np.uint8]]] = []
        self._quit_after = quit_after

    def show(
        self,
        frame: ProcessedFrame,
        diagnostics: DisplayDiagnostics,
        *,
        debug: bool,
    ) -> None:
        self.processed_frames.append(frame)
        self.diagnostics.append(diagnostics)
        self.debug_states.append(debug)
        self.rendered_frames.append(render_camera_frame(frame, diagnostics, debug=debug))

    def poll(self) -> CameraCommand:
        return (
            CameraCommand.QUIT
            if len(self.diagnostics) >= self._quit_after
            else CameraCommand.CONTINUE
        )

    def close(self) -> None:
        pass


class _PacedSource(_Source):
    def __init__(self, frames: Sequence[FramePacket], display: _ObservationDisplay) -> None:
        super().__init__(frames)
        self._display = display
        self._submitted = 0

    def read(self, timeout_seconds: float | None = None) -> FramePacket | None:
        if self._submitted > len(self._display.diagnostics):
            return None
        frame = super().read(timeout_seconds)
        if frame is not None:
            self._submitted += 1
        return frame


def _hand(
    handedness: Handedness,
    wrist_x: float,
    scale: float,
    pinch_ratio: float,
    *,
    open_palm: bool = False,
) -> DetectedHand:
    points = [NormalizedLandmark(wrist_x, 0.8, 0.0) for _ in range(21)]
    points[9] = NormalizedLandmark(wrist_x, 0.8 - scale, 0.0)
    points[8] = NormalizedLandmark(wrist_x + scale * pinch_ratio, 0.6, 0.0)
    for tip, pip in ((8, 6), (12, 10), (16, 14), (20, 18)):
        points[pip] = NormalizedLandmark(wrist_x, 0.8 - scale * 0.55, 0.0)
        points[tip] = NormalizedLandmark(
            points[tip].x,
            0.8 - scale * (1.15 if open_palm else 0.35),
            0.0,
        )
    points[4] = NormalizedLandmark(wrist_x, points[8].y, 0.0)
    return DetectedHand(handedness, 0.99, tuple(points))


if __name__ == "__main__":
    unittest.main()
