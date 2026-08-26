from __future__ import annotations

import threading
import unittest

import numpy as np

from magicians_eraser.hand_observation import HandIdentity
from magicians_eraser.lasso import LassoCandidate, NormalizedPoint
from magicians_eraser.target_acquisition import (
    MaskRejectionReason,
    TargetAcquisitionConfig,
    TargetAcquisitionPhase,
    TargetMaskAccepted,
    TargetMaskAcquisition,
    build_acquisition_prompt,
    evaluate_mask_stability,
    validate_mask_candidate,
)
from magicians_eraser.temporal import FramePacket, MaskCandidate, MaskResult, TargetPrompt


class TargetPromptTests(unittest.TestCase):
    def test_polygon_geometry_changes_prompts_beyond_the_same_tight_box(self) -> None:
        rectangle = np.zeros((20, 20), dtype=np.bool_)
        rectangle[2:16, 2:16] = True
        concave = rectangle.copy()
        concave[8:16, 8:16] = False
        configuration = TargetAcquisitionConfig(positive_point_count=3, negative_point_count=12)

        rectangle_prompt = build_acquisition_prompt(_lasso_candidate(rectangle), configuration)
        concave_prompt = build_acquisition_prompt(_lasso_candidate(concave), configuration)

        np.testing.assert_array_equal(
            concave_prompt.segmenter_prompt.box_xyxy,
            np.array([2.0, 2.0, 15.0, 15.0], dtype=np.float32),
        )
        positive = concave_prompt.segmenter_prompt.points_xy[
            concave_prompt.segmenter_prompt.point_labels == 1
        ].astype(np.int32)
        negative = concave_prompt.segmenter_prompt.points_xy[
            concave_prompt.segmenter_prompt.point_labels == 0
        ].astype(np.int32)
        self.assertEqual(len(positive), 3)
        self.assertEqual(len(negative), 12)
        self.assertTrue(all(concave[y, x] for x, y in positive))
        self.assertTrue(all(not concave[y, x] for x, y in negative))
        self.assertTrue(any(rectangle[y, x] for x, y in negative))
        self.assertFalse(
            np.array_equal(
                rectangle_prompt.segmenter_prompt.points_xy,
                concave_prompt.segmenter_prompt.points_xy,
            )
        )
        self.assertFalse(concave_prompt.allowed_region.flags.writeable)

    def test_lasso_geometry_can_change_candidate_acceptance(self) -> None:
        rectangle = np.zeros((20, 20), dtype=np.bool_)
        rectangle[2:18, 2:18] = True
        concave = rectangle.copy()
        concave[10:18, 10:18] = False
        candidate_mask = np.zeros((20, 20), dtype=np.bool_)
        candidate_mask[5:15, 5:15] = True
        candidate = MaskCandidate(candidate_mask, backend_score=0.9)
        no_hands = np.zeros((20, 20), dtype=np.bool_)
        configuration = TargetAcquisitionConfig(minimum_lasso_containment=0.9)

        rectangle_result = validate_mask_candidate(
            candidate,
            build_acquisition_prompt(_lasso_candidate(rectangle), configuration),
            no_hands,
            configuration,
        )
        concave_result = validate_mask_candidate(
            candidate,
            build_acquisition_prompt(_lasso_candidate(concave), configuration),
            no_hands,
            configuration,
        )

        self.assertTrue(rectangle_result.accepted)
        self.assertFalse(concave_result.accepted)
        self.assertIn(MaskRejectionReason.OUTSIDE_LASSO, concave_result.rejection_reasons)

    def test_stationary_masks_pass_while_target_motion_is_rejected(self) -> None:
        allowed = np.zeros((20, 20), dtype=np.bool_)
        allowed[1:19, 1:19] = True
        prompt = build_acquisition_prompt(_lasso_candidate(allowed))
        no_hands = np.zeros((20, 20), dtype=np.bool_)
        configuration = TargetAcquisitionConfig(
            stability_frame_count=3,
            minimum_stability_iou=0.8,
            maximum_centroid_shift=0.05,
        )

        stationary = np.zeros((20, 20), dtype=np.bool_)
        stationary[5:12, 5:12] = True
        moved = np.zeros((20, 20), dtype=np.bool_)
        moved[8:15, 8:15] = True
        stationary_validations = tuple(
            validate_mask_candidate(MaskCandidate(stationary, 0.9), prompt, no_hands, configuration)
            for _ in range(3)
        )
        moved_validations = (
            stationary_validations[0],
            validate_mask_candidate(MaskCandidate(moved, 0.9), prompt, no_hands, configuration),
            validate_mask_candidate(MaskCandidate(moved, 0.9), prompt, no_hands, configuration),
        )

        self.assertTrue(evaluate_mask_stability(stationary_validations, configuration).accepted)
        motion = evaluate_mask_stability(moved_validations, configuration)
        self.assertFalse(motion.accepted)
        self.assertIn(MaskRejectionReason.UNSTABLE, motion.rejection_reasons)
        self.assertIn(MaskRejectionReason.TARGET_MOVED, motion.rejection_reasons)

    def test_candidate_safety_rejects_area_edge_fragmentation_and_hand_overlap(self) -> None:
        allowed = np.zeros((20, 20), dtype=np.bool_)
        allowed[1:19, 1:19] = True
        configuration = TargetAcquisitionConfig(
            minimum_lasso_containment=0.0,
            minimum_relative_area=0.02,
            maximum_components=1,
            minimum_largest_component=0.8,
            maximum_hand_overlap=0.1,
        )
        prompt = build_acquisition_prompt(_lasso_candidate(allowed), configuration)
        no_hands = np.zeros((20, 20), dtype=np.bool_)

        tiny = np.zeros((20, 20), dtype=np.bool_)
        tiny[5, 5] = True
        edge = np.zeros((20, 20), dtype=np.bool_)
        edge[0:5, 5:10] = True
        fragmented = np.zeros((20, 20), dtype=np.bool_)
        fragmented[3:6, 3:6] = True
        fragmented[8:11, 8:11] = True
        overlapping_hand = np.zeros((20, 20), dtype=np.bool_)
        overlapping_hand[5:12, 5:12] = True
        scenarios = (
            (tiny, no_hands, MaskRejectionReason.AREA_IMPLAUSIBLE),
            (edge, no_hands, MaskRejectionReason.FRAME_EDGE_CONTACT),
            (fragmented, no_hands, MaskRejectionReason.FRAGMENTED),
            (overlapping_hand, overlapping_hand, MaskRejectionReason.HAND_OVERLAP),
        )

        for mask, hands, expected_reason in scenarios:
            with self.subTest(reason=expected_reason):
                validation = validate_mask_candidate(
                    MaskCandidate(mask, 0.5),
                    prompt,
                    hands,
                    configuration,
                )
                self.assertFalse(validation.accepted)
                self.assertIn(expected_reason, validation.rejection_reasons)


class TargetMaskAcquisitionTests(unittest.TestCase):
    def test_stationary_candidates_emit_an_accepted_acquisition_input(self) -> None:
        allowed = np.zeros((20, 20), dtype=np.bool_)
        allowed[2:18, 2:18] = True
        target = np.zeros((20, 20), dtype=np.bool_)
        target[5:15, 6:14] = True
        segmenter = _ScriptedSegmenter((target, target, target))
        acquisition = TargetMaskAcquisition(
            segmenter,
            TargetAcquisitionConfig(stability_frame_count=3),
        )
        acquisition.begin(_lasso_candidate(allowed))

        for frame_id in range(3):
            acquisition.submit(
                _frame(frame_id),
                np.zeros((20, 20), dtype=np.bool_),
            )
            self.assertTrue(segmenter.wait_for_proposals(frame_id + 1))
        acquisition.close()

        self.assertEqual(acquisition.view.phase, TargetAcquisitionPhase.ACCEPTED)
        self.assertIsNotNone(acquisition.view.accepted_mask)
        accepted = [event for event in acquisition.events if isinstance(event, TargetMaskAccepted)]
        self.assertEqual(len(accepted), 1)
        self.assertEqual(accepted[0].acquisition.frame.frame_id, 2)
        self.assertTrue(np.array_equal(accepted[0].acquisition.mask, target))
        self.assertEqual(accepted[0].acquisition.stability.frame_count, 3)
        self.assertTrue(segmenter.closed)

    def test_slow_proposals_use_a_capacity_one_latest_frame_handoff(self) -> None:
        allowed = np.zeros((20, 20), dtype=np.bool_)
        allowed[2:18, 2:18] = True
        target = np.zeros((20, 20), dtype=np.bool_)
        target[5:15, 5:15] = True
        started = threading.Event()
        release = threading.Event()
        segmenter = _BlockingProposalSegmenter(target, started, release)
        acquisition = TargetMaskAcquisition(segmenter)
        acquisition.begin(_lasso_candidate(allowed))

        acquisition.submit(_frame(0), np.zeros((20, 20), dtype=np.bool_))
        self.assertTrue(started.wait(timeout=1.0))
        for frame_id in range(1, 7):
            acquisition.submit(_frame(frame_id), np.zeros((20, 20), dtype=np.bool_))

        self.assertGreaterEqual(acquisition.view.dropped_frames, 4)
        self.assertEqual(acquisition.view.phase, TargetAcquisitionPhase.EVALUATING)
        release.set()
        acquisition.close()
        self.assertTrue(segmenter.closed)

    def test_reset_discards_a_proposal_that_finishes_after_reset(self) -> None:
        allowed = np.zeros((20, 20), dtype=np.bool_)
        allowed[2:18, 2:18] = True
        target = np.zeros((20, 20), dtype=np.bool_)
        target[5:15, 5:15] = True
        started = threading.Event()
        release = threading.Event()
        segmenter = _BlockingProposalSegmenter(target, started, release)
        acquisition = TargetMaskAcquisition(segmenter)
        acquisition.begin(_lasso_candidate(allowed))

        acquisition.submit(_frame(0), np.zeros((20, 20), dtype=np.bool_))
        self.assertTrue(started.wait(timeout=1.0))
        acquisition.reset()
        release.set()
        self.assertTrue(segmenter.wait_for_proposals(1))
        acquisition.close()

        self.assertEqual(acquisition.view.phase, TargetAcquisitionPhase.IDLE)
        self.assertIsNone(acquisition.view.candidate_mask)
        self.assertFalse(any(isinstance(event, TargetMaskAccepted) for event in acquisition.events))


def _frame(frame_id: int) -> FramePacket:
    return FramePacket(
        frame_id=frame_id,
        captured_at_ns=1_000_000_000 + frame_id * 100_000_000,
        bgr=np.zeros((20, 20, 3), dtype=np.uint8),
    )


class _ScriptedSegmenter:
    def __init__(self, masks: tuple[np.ndarray[tuple[int, ...], np.dtype[np.bool_]], ...]) -> None:
        self._masks = masks
        self._condition = threading.Condition()
        self.proposals: list[TargetPrompt] = []
        self.closed = False

    def propose(self, frame: FramePacket, prompt: TargetPrompt) -> list[MaskCandidate]:
        del frame
        with self._condition:
            mask = self._masks[len(self.proposals)]
            self.proposals.append(prompt)
            self._condition.notify_all()
        return [MaskCandidate(mask, 0.9)]

    def wait_for_proposals(self, count: int) -> bool:
        with self._condition:
            return self._condition.wait_for(
                lambda: len(self.proposals) >= count,
                timeout=1.0,
            )

    def initialize(
        self,
        frame: FramePacket,
        target_id: str,
        initial_mask: np.ndarray[tuple[int, ...], np.dtype[np.bool_]],
    ) -> MaskResult:
        raise AssertionError("Ticket 09 must not initialize temporal tracking")

    def track(self, frame: FramePacket) -> MaskResult:
        raise AssertionError("Ticket 09 must not track a Target")

    def reset(self) -> None:
        pass

    def close(self) -> None:
        self.closed = True


class _BlockingProposalSegmenter(_ScriptedSegmenter):
    def __init__(
        self,
        mask: np.ndarray[tuple[int, ...], np.dtype[np.bool_]],
        started: threading.Event,
        release: threading.Event,
    ) -> None:
        super().__init__((mask, mask))
        self._started = started
        self._release = release

    def propose(self, frame: FramePacket, prompt: TargetPrompt) -> list[MaskCandidate]:
        self._started.set()
        self._release.wait(timeout=1.0)
        return super().propose(frame, prompt)


def _lasso_candidate(mask: np.ndarray[tuple[int, ...], np.dtype[np.bool_]]) -> LassoCandidate:
    return LassoCandidate(
        controlling_hand=HandIdentity(1),
        started_frame_id=1,
        started_at_ns=1_000_000_000,
        completed_frame_id=2,
        completed_at_ns=1_100_000_000,
        points=(
            NormalizedPoint(0.1, 0.1),
            NormalizedPoint(0.8, 0.1),
            NormalizedPoint(0.8, 0.8),
            NormalizedPoint(0.1, 0.8),
            NormalizedPoint(0.1, 0.1),
        ),
        mask=mask,
    )


if __name__ == "__main__":
    unittest.main()
