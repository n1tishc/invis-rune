from __future__ import annotations

import threading
import unittest

import numpy as np

from magicians_eraser.hand_observation import HandIdentity
from magicians_eraser.lasso import LassoCandidate, NormalizedPoint
from magicians_eraser.target_acquisition import (
    StabilityEvidence,
    TargetAcquisitionInput,
    build_acquisition_prompt,
)
from magicians_eraser.target_tracking import (
    TargetTracked,
    TargetTracker,
    TargetTrackingConfig,
    TargetTrackingFailureReason,
    TargetTrackingPhase,
)
from magicians_eraser.temporal import FramePacket, MaskCandidate, MaskResult, TargetPrompt


class TargetTrackingTests(unittest.TestCase):
    def test_slow_tracker_discards_superseded_unprocessed_frames(self) -> None:
        initial_mask = _mask(2)
        segmenter = _SlowTrackingSegmenter(initial_mask)
        tracker = TargetTracker(segmenter)

        self.assertTrue(tracker.initialize(_acquisition(_frame(10), initial_mask)))
        self.assertTrue(segmenter.wait_for_calls(1))
        self.assertTrue(tracker.submit(_frame(11)))
        self.assertTrue(segmenter.wait_for_tracking_start())
        for frame_id in range(12, 21):
            self.assertTrue(tracker.submit(_frame(frame_id)))
        segmenter.release_tracking()
        self.assertTrue(segmenter.wait_for_calls(3))
        tracker.close()

        tracked_frame_ids = [
            frame.frame_id for operation, frame, _target in segmenter.calls if operation == "track"
        ]
        self.assertEqual(tracked_frame_ids, [11, 20])
        self.assertGreaterEqual(tracker.view.dropped_frames, 8)

    def test_tracking_event_history_stays_bounded_while_the_target_moves(self) -> None:
        initial_mask = _mask(2)
        segmenter = _ScriptedSegmenter((initial_mask,) * 6)
        tracker = TargetTracker(segmenter)

        self.assertTrue(tracker.initialize(_acquisition(_frame(10), initial_mask)))
        self.assertTrue(segmenter.wait_for_calls(1))
        for frame_id in range(11, 16):
            self.assertTrue(tracker.submit(_frame(frame_id)))
            self.assertTrue(segmenter.wait_for_calls(frame_id - 9))

        tracker.close()

        self.assertLessEqual(len(tracker.events), 3)
        tracked = [event for event in tracker.events if isinstance(event, TargetTracked)]
        self.assertEqual(len(tracked), 1)

    def test_assigns_one_target_identity_and_tracks_that_identity(self) -> None:
        frame = _frame(10)
        initial_mask = _mask(2)
        moved_mask = _mask(4)
        segmenter = _ScriptedSegmenter((initial_mask, moved_mask))
        tracker = TargetTracker(segmenter, TargetTrackingConfig(backend_name="edgetam"))

        self.assertTrue(tracker.initialize(_acquisition(frame, initial_mask)))
        self.assertTrue(segmenter.wait_for_calls(1))
        self.assertEqual(tracker.view.phase, TargetTrackingPhase.TRACKING)
        self.assertEqual(tracker.view.target_id, "target-1")
        initialized = tracker.view.result
        self.assertIsNotNone(initialized)
        assert initialized is not None
        self.assertEqual(initialized.frame_id, 10)
        self.assertEqual(initialized.target_id, "target-1")

        next_frame = _frame(11)
        self.assertTrue(tracker.submit(next_frame))
        self.assertTrue(segmenter.wait_for_calls(2))
        tracker.close()

        tracked = tracker.view.result
        self.assertIsNotNone(tracked)
        assert tracked is not None
        self.assertEqual(tracked.frame_id, 11)
        self.assertEqual(tracked.target_id, "target-1")
        self.assertTrue(np.array_equal(tracked.mask, moved_mask))
        self.assertTrue(segmenter.closed)

    def test_rejects_unrelated_or_stale_initialization_results_and_clears_partial_state(
        self,
    ) -> None:
        frame = _frame(10)
        initial_mask = _mask(2)
        scenarios = (
            ("wrong-target", TargetTrackingFailureReason.UNRELATED_RESULT),
            ("wrong-frame", TargetTrackingFailureReason.STALE_RESULT),
        )

        for result_kind, expected_reason in scenarios:
            with self.subTest(result_kind=result_kind):
                segmenter = _InvalidResultSegmenter(result_kind, initial_mask)
                tracker = TargetTracker(segmenter)

                self.assertTrue(tracker.initialize(_acquisition(frame, initial_mask)))
                self.assertTrue(segmenter.wait_for_calls(1))
                tracker.close()

                self.assertEqual(tracker.view.phase, TargetTrackingPhase.REJECTED)
                self.assertIsNone(tracker.view.target_id)
                self.assertIsNone(tracker.view.result)
                self.assertEqual(tracker.view.failure_reason, expected_reason)
                self.assertTrue(tracker.view.allows_lasso)
                self.assertEqual(segmenter.reset_count, 1)

    def test_rejected_initialization_releases_capacity_for_a_new_target_identity(self) -> None:
        frame = _frame(10)
        initial_mask = _mask(2)
        segmenter = _RetryingSegmenter(initial_mask)
        tracker = TargetTracker(segmenter)

        self.assertTrue(tracker.initialize(_acquisition(frame, initial_mask)))
        self.assertTrue(segmenter.wait_for_calls(1))
        self.assertEqual(tracker.view.phase, TargetTrackingPhase.REJECTED)
        self.assertTrue(tracker.initialize(_acquisition(_frame(11), initial_mask)))
        self.assertTrue(segmenter.wait_for_calls(2))
        tracker.close()

        self.assertEqual(tracker.view.phase, TargetTrackingPhase.TRACKING)
        self.assertEqual(tracker.view.target_id, "target-2")
        self.assertEqual(segmenter.reset_count, 1)

    def test_rejects_a_tracking_mask_result_for_a_different_frame(self) -> None:
        frame = _frame(10)
        initial_mask = _mask(2)
        segmenter = _WrongTrackingFrameSegmenter(initial_mask, _mask(4))
        tracker = TargetTracker(segmenter)

        self.assertTrue(tracker.initialize(_acquisition(frame, initial_mask)))
        self.assertTrue(segmenter.wait_for_calls(1))
        self.assertTrue(tracker.submit(_frame(11)))
        self.assertTrue(segmenter.wait_for_calls(2))
        tracker.close()

        self.assertEqual(tracker.view.phase, TargetTrackingPhase.REJECTED)
        self.assertEqual(tracker.view.failure_reason, TargetTrackingFailureReason.STALE_RESULT)
        self.assertIsNone(tracker.view.result)
        self.assertEqual(segmenter.reset_count, 1)

    def test_reset_clears_target_identity_and_allows_later_initialization(self) -> None:
        initial_mask = _mask(2)
        segmenter = _ResettableSegmenter(initial_mask)
        tracker = TargetTracker(segmenter)

        self.assertTrue(tracker.initialize(_acquisition(_frame(10), initial_mask)))
        self.assertTrue(segmenter.wait_for_calls(1))
        tracker.reset()

        self.assertEqual(tracker.view.phase, TargetTrackingPhase.IDLE)
        self.assertIsNone(tracker.view.target_id)
        self.assertIsNone(tracker.view.result)
        self.assertTrue(tracker.view.allows_lasso)
        self.assertEqual(segmenter.reset_count, 1)
        self.assertTrue(tracker.initialize(_acquisition(_frame(11), initial_mask)))
        self.assertTrue(segmenter.wait_for_calls(2))
        tracker.close()

        self.assertEqual(tracker.view.target_id, "target-2")

    def test_selected_target_mask_remains_distinct_from_a_similar_nearby_object_in_motion(
        self,
    ) -> None:
        selected_initial = _mask(2)
        selected_moved = _mask(4)
        similar_nearby_object = _mask(8)
        initial_frame = _two_object_frame(10)
        moved_frame = _two_object_frame(11)
        segmenter = _ScriptedSegmenter((selected_initial, selected_moved))
        tracker = TargetTracker(segmenter)

        self.assertTrue(tracker.initialize(_acquisition(initial_frame, selected_initial)))
        self.assertTrue(segmenter.wait_for_calls(1))
        self.assertTrue(tracker.submit(moved_frame))
        self.assertTrue(segmenter.wait_for_calls(2))
        tracker.close()

        result = tracker.view.result
        self.assertIsNotNone(result)
        assert result is not None
        self.assertEqual(result.target_id, "target-1")
        self.assertTrue(np.array_equal(result.mask, selected_moved))
        self.assertFalse(np.any(result.mask & similar_nearby_object))


def _frame(frame_id: int) -> FramePacket:
    return FramePacket(
        frame_id=frame_id,
        captured_at_ns=1_000_000_000 + frame_id * 100_000_000,
        bgr=np.zeros((10, 12, 3), dtype=np.uint8),
    )


def _mask(column: int) -> np.ndarray[tuple[int, ...], np.dtype[np.bool_]]:
    mask = np.zeros((10, 12), dtype=np.bool_)
    mask[3:7, column : column + 3] = True
    return mask


def _two_object_frame(frame_id: int) -> FramePacket:
    pixels = np.zeros((10, 12, 3), dtype=np.uint8)
    pixels[3:7, 2:5] = (255, 255, 255)
    pixels[3:7, 8:11] = (255, 255, 255)
    return FramePacket(
        frame_id=frame_id,
        captured_at_ns=1_000_000_000 + frame_id * 100_000_000,
        bgr=pixels,
    )


def _acquisition(
    frame: FramePacket,
    mask: np.ndarray[tuple[int, ...], np.dtype[np.bool_]],
) -> TargetAcquisitionInput:
    allowed = np.zeros(mask.shape, dtype=np.bool_)
    allowed[1:-1, 1:-1] = True
    lasso = LassoCandidate(
        controlling_hand=HandIdentity(1),
        started_frame_id=frame.frame_id,
        started_at_ns=frame.captured_at_ns,
        completed_frame_id=frame.frame_id,
        completed_at_ns=frame.captured_at_ns,
        points=(
            NormalizedPoint(0.1, 0.1),
            NormalizedPoint(0.9, 0.1),
            NormalizedPoint(0.9, 0.9),
            NormalizedPoint(0.1, 0.9),
            NormalizedPoint(0.1, 0.1),
        ),
        mask=allowed,
    )
    return TargetAcquisitionInput(
        frame=frame,
        mask=mask,
        prompt=build_acquisition_prompt(lasso),
        lasso=lasso,
        stability=StabilityEvidence(3, 1.0, 0.0, ()),
    )


class _ScriptedSegmenter:
    def __init__(self, masks: tuple[np.ndarray[tuple[int, ...], np.dtype[np.bool_]], ...]) -> None:
        self._masks = iter(masks)
        self._condition = threading.Condition()
        self.calls: list[tuple[str, FramePacket, str]] = []
        self.closed = False

    def propose(self, frame: FramePacket, prompt: TargetPrompt) -> list[MaskCandidate]:
        raise AssertionError("acquisition owns proposal requests")

    def initialize(
        self,
        frame: FramePacket,
        target_id: str,
        initial_mask: np.ndarray[tuple[int, ...], np.dtype[np.bool_]],
    ) -> MaskResult:
        del initial_mask
        return self._result("initialize", frame, target_id)

    def track(self, frame: FramePacket) -> MaskResult:
        return self._result("track", frame, "target-1")

    def reset(self) -> None:
        pass

    def close(self) -> None:
        self.closed = True

    def wait_for_calls(self, count: int) -> bool:
        with self._condition:
            return self._condition.wait_for(lambda: len(self.calls) >= count, timeout=1.0)

    def _result(self, operation: str, frame: FramePacket, target_id: str) -> MaskResult:
        mask = next(self._masks)
        with self._condition:
            self.calls.append((operation, frame, target_id))
            self._condition.notify_all()
        return MaskResult(target_id, frame.frame_id, frame.captured_at_ns, mask, 0.8, 4.0)


class _SlowTrackingSegmenter(_ScriptedSegmenter):
    def __init__(self, mask: np.ndarray[tuple[int, ...], np.dtype[np.bool_]]) -> None:
        super().__init__((mask, mask, mask))
        self._tracking_started = threading.Event()
        self._release_tracking = threading.Event()

    def track(self, frame: FramePacket) -> MaskResult:
        self._tracking_started.set()
        self._release_tracking.wait(timeout=1.0)
        return self._result("track", frame, "target-1")

    def wait_for_tracking_start(self) -> bool:
        return self._tracking_started.wait(timeout=1.0)

    def release_tracking(self) -> None:
        self._release_tracking.set()


class _InvalidResultSegmenter(_ScriptedSegmenter):
    def __init__(
        self,
        result_kind: str,
        mask: np.ndarray[tuple[int, ...], np.dtype[np.bool_]],
    ) -> None:
        super().__init__((mask,))
        self._result_kind = result_kind
        self.reset_count = 0

    def initialize(
        self,
        frame: FramePacket,
        target_id: str,
        initial_mask: np.ndarray[tuple[int, ...], np.dtype[np.bool_]],
    ) -> MaskResult:
        result = super().initialize(frame, target_id, initial_mask)
        if self._result_kind == "wrong-target":
            return MaskResult(
                "target-other",
                result.frame_id,
                result.captured_at_ns,
                result.mask,
                result.backend_score,
                result.inference_ms,
            )
        return MaskResult(
            result.target_id,
            result.frame_id + 1,
            result.captured_at_ns + 1,
            result.mask,
            result.backend_score,
            result.inference_ms,
        )

    def reset(self) -> None:
        self.reset_count += 1


class _RetryingSegmenter(_ScriptedSegmenter):
    def __init__(self, mask: np.ndarray[tuple[int, ...], np.dtype[np.bool_]]) -> None:
        super().__init__((mask, mask))
        self._attempt = 0
        self.reset_count = 0

    def initialize(
        self,
        frame: FramePacket,
        target_id: str,
        initial_mask: np.ndarray[tuple[int, ...], np.dtype[np.bool_]],
    ) -> MaskResult:
        self._attempt += 1
        result = super().initialize(frame, target_id, initial_mask)
        if self._attempt == 1:
            return MaskResult(
                "target-other",
                result.frame_id,
                result.captured_at_ns,
                result.mask,
                result.backend_score,
                result.inference_ms,
            )
        return result

    def reset(self) -> None:
        self.reset_count += 1


class _WrongTrackingFrameSegmenter(_ScriptedSegmenter):
    def __init__(
        self,
        initial_mask: np.ndarray[tuple[int, ...], np.dtype[np.bool_]],
        moved_mask: np.ndarray[tuple[int, ...], np.dtype[np.bool_]],
    ) -> None:
        super().__init__((initial_mask, moved_mask))
        self.reset_count = 0

    def track(self, frame: FramePacket) -> MaskResult:
        result = super().track(frame)
        return MaskResult(
            result.target_id,
            result.frame_id + 1,
            result.captured_at_ns + 1,
            result.mask,
            result.backend_score,
            result.inference_ms,
        )

    def reset(self) -> None:
        self.reset_count += 1


class _ResettableSegmenter(_ScriptedSegmenter):
    def __init__(self, mask: np.ndarray[tuple[int, ...], np.dtype[np.bool_]]) -> None:
        super().__init__((mask, mask))
        self.reset_count = 0

    def reset(self) -> None:
        self.reset_count += 1


if __name__ == "__main__":
    unittest.main()
