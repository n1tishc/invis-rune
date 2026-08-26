from __future__ import annotations

import unittest

import numpy as np

from magicians_eraser.hand_observation import (
    HandIdentity,
    HandObservation,
    ObservedHand,
)
from magicians_eraser.lasso import (
    LassoCancellationReason,
    LassoCancelled,
    LassoCompleted,
    LassoConfig,
    LassoController,
    LassoPhase,
    LassoRejected,
    LassoRejectionReason,
)
from tests.lasso_support import observed_hand as _hand


class LassoControllerTests(unittest.TestCase):
    def test_initiating_hand_owns_and_completes_a_valid_lasso(self) -> None:
        controller = LassoController(
            LassoConfig(
                sample_distance=0.05,
                minimum_duration_ms=200.0,
                minimum_path_length=0.5,
                minimum_area=0.05,
            ),
            canonical_resolution=(100, 80),
        )
        owner = HandIdentity(1)
        other = HandIdentity(2)

        controller.observe(_observation(0, 0, (_hand(owner, 0.2, 0.2, pinching=True),)))
        controller.observe(
            _observation(
                1,
                100_000_000,
                (
                    _hand(owner, 0.8, 0.2, pinching=True),
                    _hand(other, 0.5, 0.5, pinching=True),
                ),
            )
        )
        controller.observe(
            _observation(
                2,
                200_000_000,
                (
                    _hand(owner, 0.8, 0.8, pinching=True),
                    _hand(other, 0.5, 0.5, pinching=False),
                ),
            )
        )
        self.assertEqual(controller.view.phase, LassoPhase.DRAWING)
        self.assertEqual(controller.view.controlling_hand, owner)
        controller.observe(_observation(3, 300_000_000, (_hand(owner, 0.2, 0.8, pinching=False),)))

        self.assertEqual(controller.view.phase, LassoPhase.IDLE)
        completed = [event for event in controller.events if isinstance(event, LassoCompleted)]
        self.assertEqual(len(completed), 1)
        candidate = completed[0].candidate
        self.assertEqual(candidate.controlling_hand, owner)
        self.assertEqual(candidate.started_frame_id, 0)
        self.assertEqual(candidate.completed_frame_id, 3)
        self.assertEqual(candidate.started_at_ns, 0)
        self.assertEqual(candidate.completed_at_ns, 300_000_000)
        self.assertGreater(len(candidate.points), 4)
        self.assertEqual(candidate.mask.shape, (80, 100))
        self.assertEqual(candidate.mask.dtype, np.bool_)
        self.assertTrue(candidate.mask[40, 50])
        self.assertFalse(candidate.mask.flags.writeable)

    def test_brief_lasso_is_rejected_with_retry_feedback(self) -> None:
        controller = LassoController(
            LassoConfig(
                sample_distance=0.05,
                minimum_duration_ms=500.0,
                minimum_path_length=0.2,
                minimum_area=0.01,
            ),
            canonical_resolution=(100, 80),
        )
        owner = HandIdentity(1)

        for frame_id, (x, y, pinching) in enumerate(
            ((0.2, 0.2, True), (0.8, 0.2, True), (0.8, 0.8, True), (0.2, 0.8, False))
        ):
            controller.observe(
                _observation(
                    frame_id,
                    frame_id * 100_000_000,
                    (_hand(owner, x, y, pinching=pinching),),
                )
            )

        rejected = [event for event in controller.events if isinstance(event, LassoRejected)]
        self.assertEqual(len(rejected), 1)
        self.assertEqual(rejected[0].reason, LassoRejectionReason.TOO_BRIEF)
        self.assertEqual(controller.view.rejection_reason, LassoRejectionReason.TOO_BRIEF)
        self.assertIn("Retry", controller.view.presentation_message or "")

    def test_self_intersecting_lasso_is_rejected_as_invalid_geometry(self) -> None:
        controller = LassoController(
            LassoConfig(
                sample_distance=0.05,
                minimum_duration_ms=100.0,
                minimum_path_length=0.2,
                minimum_area=0.001,
            ),
            canonical_resolution=(100, 80),
        )
        owner = HandIdentity(1)

        for frame_id, (x, y, pinching) in enumerate(
            ((0.2, 0.2, True), (0.8, 0.8, True), (0.2, 0.8, True), (0.8, 0.2, False))
        ):
            controller.observe(
                _observation(
                    frame_id,
                    frame_id * 100_000_000,
                    (_hand(owner, x, y, pinching=pinching),),
                )
            )

        rejected = [event for event in controller.events if isinstance(event, LassoRejected)]
        self.assertEqual(rejected[-1].reason, LassoRejectionReason.INVALID_GEOMETRY)
        self.assertFalse(any(isinstance(event, LassoCompleted) for event in controller.events))

    def test_touching_and_overlapping_lassos_are_invalid_geometry(self) -> None:
        paths = {
            "repeated interior vertex": (
                (0.1, 0.1),
                (0.9, 0.1),
                (0.9, 0.9),
                (0.1, 0.9),
                (0.9, 0.1),
                (0.1, 0.5),
            ),
            "overlapping segment": (
                (0.1, 0.1),
                (0.9, 0.1),
                (0.9, 0.9),
                (0.1, 0.9),
                (0.5, 0.9),
                (0.9, 0.9),
                (0.1, 0.5),
            ),
        }
        for scenario, points in paths.items():
            with self.subTest(scenario=scenario):
                controller = LassoController(
                    LassoConfig(
                        sample_distance=0.05,
                        minimum_duration_ms=100.0,
                        minimum_path_length=0.2,
                        minimum_area=0.01,
                    ),
                    canonical_resolution=(100, 80),
                )
                _trace(controller, HandIdentity(1), points)

                rejected = [
                    event for event in controller.events if isinstance(event, LassoRejected)
                ]
                self.assertEqual(
                    rejected[-1].reason,
                    LassoRejectionReason.INVALID_GEOMETRY,
                )

    def test_controlling_hand_loss_cancels_without_completing(self) -> None:
        controller = LassoController(canonical_resolution=(100, 80))
        owner = HandIdentity(1)
        controller.observe(_observation(0, 0, (_hand(owner, 0.2, 0.2, pinching=True),)))
        controller.observe(_observation(1, 100_000_000, ()))

        cancelled = [event for event in controller.events if isinstance(event, LassoCancelled)]
        self.assertEqual(cancelled[-1].reason, LassoCancellationReason.CONTROLLING_HAND_LOST)
        self.assertEqual(controller.view.phase, LassoPhase.IDLE)
        self.assertFalse(any(isinstance(event, LassoCompleted) for event in controller.events))

    def test_short_lasso_is_rejected_before_area_validation(self) -> None:
        controller = LassoController(
            LassoConfig(
                sample_distance=0.05,
                minimum_duration_ms=100.0,
                minimum_path_length=2.5,
                minimum_area=0.01,
            ),
            canonical_resolution=(100, 80),
        )
        owner = HandIdentity(1)
        _trace(
            controller,
            owner,
            ((0.2, 0.2), (0.8, 0.2), (0.8, 0.8), (0.2, 0.8)),
        )

        rejected = [event for event in controller.events if isinstance(event, LassoRejected)]
        self.assertEqual(rejected[-1].reason, LassoRejectionReason.TOO_SHORT)

    def test_tiny_area_lasso_is_rejected(self) -> None:
        controller = LassoController(
            LassoConfig(
                sample_distance=0.005,
                minimum_duration_ms=100.0,
                minimum_path_length=0.5,
                minimum_area=0.02,
            ),
            canonical_resolution=(100, 80),
        )
        owner = HandIdentity(1)
        _trace(
            controller,
            owner,
            ((0.2, 0.5), (0.8, 0.5), (0.8, 0.51), (0.2, 0.51)),
        )

        rejected = [event for event in controller.events if isinstance(event, LassoRejected)]
        self.assertEqual(rejected[-1].reason, LassoRejectionReason.TOO_SMALL)

    def test_active_trail_is_distance_resampled(self) -> None:
        controller = LassoController(
            LassoConfig(sample_distance=0.1),
            canonical_resolution=(100, 80),
        )
        owner = HandIdentity(1)
        controller.observe(_observation(0, 0, (_hand(owner, 0.2, 0.2, pinching=True),)))
        controller.observe(_observation(1, 100_000_000, (_hand(owner, 0.83, 0.2, pinching=True),)))

        points = controller.view.sampled_points
        spacings = [
            ((finish.x - start.x) ** 2 + (finish.y - start.y) ** 2) ** 0.5
            for start, finish in zip(points, points[1:])
        ]
        self.assertTrue(spacings)
        self.assertTrue(all(abs(spacing - 0.1) < 1e-9 for spacing in spacings))
        self.assertLess(0.83 - points[-1].x, 0.1)

    def test_resampling_follows_the_traced_path_around_a_corner(self) -> None:
        controller = LassoController(
            LassoConfig(sample_distance=0.1),
            canonical_resolution=(100, 80),
        )
        owner = HandIdentity(1)
        controller.observe(_observation(0, 0, (_hand(owner, 0.2, 0.2, pinching=True),)))
        controller.observe(_observation(1, 100_000_000, (_hand(owner, 0.26, 0.2, pinching=True),)))
        controller.observe(_observation(2, 200_000_000, (_hand(owner, 0.26, 0.28, pinching=True),)))

        sampled = controller.view.sampled_points
        self.assertEqual(len(sampled), 2)
        self.assertAlmostEqual(sampled[-1].x, 0.26)
        self.assertAlmostEqual(sampled[-1].y, 0.24)

    def test_validation_geometry_describes_the_emitted_resampled_polygon(self) -> None:
        controller = LassoController(
            LassoConfig(
                sample_distance=0.5,
                minimum_duration_ms=100.0,
                minimum_path_length=0.2,
                minimum_area=0.001,
            ),
            canonical_resolution=(100, 80),
        )
        _trace(
            controller,
            HandIdentity(1),
            ((0.2, 0.2), (0.8, 0.2), (0.8, 0.8), (0.2, 0.8)),
        )

        geometry = controller.view.geometry
        self.assertIsNotNone(geometry)
        assert geometry is not None
        self.assertAlmostEqual(geometry.area, 0.31)
        self.assertAlmostEqual(geometry.path_length, 2.172865690108165)


def _observation(
    frame_id: int,
    captured_at_ns: int,
    hands: tuple[ObservedHand, ...],
) -> HandObservation:
    return HandObservation(
        source_frame_id=frame_id,
        source_captured_at_ns=captured_at_ns,
        observed_at_ns=captured_at_ns + 1_000_000,
        hands=hands,
    )


def _trace(
    controller: LassoController,
    owner: HandIdentity,
    points: tuple[tuple[float, float], ...],
) -> None:
    for frame_id, (x, y) in enumerate(points):
        controller.observe(
            _observation(
                frame_id,
                frame_id * 100_000_000,
                (_hand(owner, x, y, pinching=frame_id < len(points) - 1),),
            )
        )


if __name__ == "__main__":
    unittest.main()
