from __future__ import annotations

import unittest
from collections.abc import Callable

import numpy as np

from magicians_eraser.calibration import CalibrationMeasurements, CleanPlate
from magicians_eraser.compositor import CANONICAL_FRAME_SHAPE, CompositorConfig
from magicians_eraser.hand_observation import (
    Handedness,
    HandIdentity,
    HandObservation,
    NormalizedLandmark,
    ObservedHand,
)
from magicians_eraser.reveal import RevealGestureConfig, RevealGestureRequest
from magicians_eraser.target_tracking import (
    TargetTrackingConfig,
    TargetTrackingPhase,
    TargetTrackingView,
)
from magicians_eraser.temporal import FramePacket, MaskResult
from magicians_eraser.vanish import VanishConfig, VanishCoordinator, VanishPhase, VanishRender


class VanishCoordinatorTests(unittest.TestCase):
    def test_replay_ignores_target_translation_without_a_reveal_gesture(self) -> None:
        coordinator, clean_plate, _target_mask = _vanished_coordinator()
        for frame_id, left in enumerate((650, 750, 850), start=2):
            translated_mask = _rectangle_mask(300, left, 100, 120)
            frame = _target_frame(frame_id, translated_mask)
            coordinator.render(
                frame,
                _tracking(frame, translated_mask),
                clean_plate,
                presented_at_ns=frame_id * 10_000_000,
            )

        self.assertEqual(_reveal_requests(coordinator), [])
        self.assertIs(coordinator.view.phase, VanishPhase.VANISHED)

    def test_replay_ignores_ordinary_target_handling_and_a_still_open_palm(self) -> None:
        cases: tuple[tuple[str, Callable[[int], ObservedHand]], ...] = (
            ("still open palm", lambda _index: _wave_hand(0.10)),
            ("pinching", lambda index: _wave_hand(0.10 + index * 0.14, pinching=True)),
            ("overlapping Target", lambda index: _wave_hand(0.45 + index * 0.01, y=0.48)),
        )
        for name, hand_at in cases:
            with self.subTest(name=name):
                coordinator, clean_plate, target_mask = _vanished_coordinator()
                for frame_id in range(2, 8):
                    frame = _target_frame(frame_id, target_mask)
                    coordinator.render(
                        frame,
                        _tracking(frame, target_mask),
                        clean_plate,
                        presented_at_ns=frame_id * 10_000_000,
                        hand_observation=_observation_for(frame, hand_at(frame_id - 2)),
                    )

                self.assertEqual(
                    _reveal_requests(coordinator),
                    [],
                )

    def test_replay_allows_either_hand_to_request_reveal(self) -> None:
        for hand_id in (1, 2):
            with self.subTest(hand_id=hand_id):
                coordinator, clean_plate, target_mask = _vanished_coordinator()
                for frame_id, x in enumerate((0.10, 0.45, 0.80, 0.45, 0.10, 0.45), start=2):
                    frame = _target_frame(frame_id, target_mask)
                    coordinator.render(
                        frame,
                        _tracking(frame, target_mask),
                        clean_plate,
                        presented_at_ns=frame_id * 10_000_000,
                        hand_observation=_observation_for(frame, _wave_hand(x, hand_id=hand_id)),
                    )

                requests = _reveal_requests(coordinator)
                self.assertEqual([request.hand_id for request in requests], [HandIdentity(hand_id)])

    def test_replay_ignores_a_complete_wave_during_the_post_vanish_cooldown(self) -> None:
        coordinator, clean_plate, target_mask = _vanished_coordinator(cooldown_ms=100)
        for frame_id, x in enumerate((0.10, 0.45, 0.80, 0.45, 0.10, 0.45), start=2):
            frame = _target_frame(frame_id, target_mask)
            rendered = coordinator.render(
                frame,
                _tracking(frame, target_mask),
                clean_plate,
                presented_at_ns=frame_id * 10_000_000,
                hand_observation=_observation_for(frame, _wave_hand(x)),
            )

        assert rendered is not None
        self.assertEqual(rendered.view.phase, VanishPhase.VANISHED)
        self.assertEqual(
            _reveal_requests(coordinator),
            [],
        )
        self.assertTrue(rendered.view.reveal_evidence[0].cooldown_remaining_ms > 0)

    def test_replay_reveals_the_vanished_target_after_an_open_palm_wave(self) -> None:
        initial_mask = _rectangle_mask(300, 500, 100, 120)
        target_mask = _rectangle_mask(400, 700, 100, 120)
        clean_plate = CleanPlate(
            np.full(CANONICAL_FRAME_SHAPE, 20, dtype=np.uint8),
            CalibrationMeasurements(0.0, 100.0, 0.0),
        )
        coordinator = VanishCoordinator(
            VanishConfig(
                dissolve_duration_ms=1,
                compositor=CompositorConfig(mask_expansion_px=0, edge_feather_px=0),
                reveal=RevealGestureConfig(
                    post_vanish_cooldown_ms=5,
                    minimum_side_to_side_amplitude_px=200,
                    minimum_direction_delta_px=40,
                    required_direction_reversals=2,
                ),
            )
        )

        for frame_id in range(2):
            frame = _target_frame(frame_id, initial_mask)
            coordinator.render(
                frame,
                _tracking(frame, initial_mask),
                clean_plate,
                presented_at_ns=frame_id * 1_000_000,
            )
        for frame_id, x in enumerate((0.10, 0.45, 0.80, 0.45, 0.10, 0.45), start=2):
            frame = _target_frame(frame_id, target_mask)
            rendered = coordinator.render(
                frame,
                _tracking(frame, target_mask),
                clean_plate,
                presented_at_ns=frame_id * 10_000_000,
                hand_observation=_observation_for(frame, _wave_hand(x)),
            )

        assert rendered is not None
        self.assertEqual(rendered.view.phase, VanishPhase.REVEALING)
        self.assertEqual(rendered.view.reveal_progress, 0.0)
        self.assertTrue(np.all(rendered.frame.bgr[target_mask] == 20))
        requests = _reveal_requests(coordinator)
        self.assertEqual(len(requests), 1)
        self.assertEqual(requests[0].target_id, "target-1")

        halfway_frame = _target_frame(8, target_mask)
        halfway = coordinator.render(
            halfway_frame,
            _tracking(halfway_frame, target_mask),
            clean_plate,
            presented_at_ns=195_000_000,
        )
        finished_frame = _target_frame(9, target_mask)
        finished = coordinator.render(
            finished_frame,
            _tracking(finished_frame, target_mask),
            clean_plate,
            presented_at_ns=320_000_000,
        )

        assert halfway is not None
        assert finished is not None
        self.assertEqual(halfway.view.reveal_progress, 0.5)
        self.assertTrue(np.all(halfway.frame.bgr[target_mask] == 110))
        self.assertEqual(finished.view.phase, VanishPhase.REVEALED)
        self.assertTrue(np.all(finished.frame.bgr[target_mask] == 200))
        self.assertTrue(np.all(finished.frame.bgr[initial_mask] == 20))

    def test_replays_a_moving_target_through_a_deterministic_dissolve(self) -> None:
        clean_plate_pixels = np.full(CANONICAL_FRAME_SHAPE, 20, dtype=np.uint8)
        clean_plate = CleanPlate(
            clean_plate_pixels,
            CalibrationMeasurements(0.0, 100.0, 0.0),
        )
        coordinator = VanishCoordinator(
            VanishConfig(
                dissolve_duration_ms=250,
                compositor=CompositorConfig(mask_expansion_px=0, edge_feather_px=0),
            )
        )
        initial_mask = _rectangle_mask(300, 400, 100, 120)
        translated_mask = _rectangle_mask(300, 600, 100, 120)
        scaled_mask = _rectangle_mask(250, 550, 180, 220)
        initial = _target_frame(0, initial_mask)
        translated = _target_frame(1, translated_mask)
        scaled = _target_frame(2, scaled_mask)
        plate_before = clean_plate.pixels.copy()

        started = coordinator.render(
            initial,
            _tracking(initial, initial_mask),
            clean_plate,
            presented_at_ns=1_000_000_000,
        )
        halfway = coordinator.render(
            translated,
            _tracking(translated, translated_mask),
            clean_plate,
            presented_at_ns=1_125_000_000,
        )
        finished = coordinator.render(
            scaled,
            _tracking(scaled, scaled_mask),
            clean_plate,
            presented_at_ns=1_250_000_000,
        )

        assert started is not None
        assert halfway is not None
        assert finished is not None
        assert finished.view.raw_mask is not None
        assert finished.view.validated_mask is not None
        assert finished.view.expanded_mask is not None
        assert finished.view.feathered_mask is not None
        assert finished.view.composed_mask is not None
        self.assertEqual(started.view.phase, VanishPhase.DISSOLVING)
        self.assertEqual(started.view.dissolve_progress, 0.0)
        self.assertTrue(np.array_equal(started.frame.bgr, initial.bgr))
        self.assertEqual(halfway.view.phase, VanishPhase.DISSOLVING)
        self.assertEqual(halfway.view.dissolve_progress, 0.5)
        self.assertTrue(np.all(halfway.frame.bgr[translated_mask] == 110))
        self.assertEqual(finished.view.phase, VanishPhase.VANISHED)
        self.assertEqual(finished.view.dissolve_progress, 1.0)
        self.assertTrue(np.all(finished.frame.bgr[scaled_mask] == 20))
        self.assertTrue(np.all(finished.frame.bgr[240, 540] == 75))
        self.assertTrue(np.array_equal(clean_plate.pixels, plate_before))
        self.assertTrue(np.array_equal(finished.view.raw_mask, scaled_mask))
        self.assertTrue(np.array_equal(finished.view.validated_mask, scaled_mask))
        self.assertTrue(np.array_equal(finished.view.expanded_mask, scaled_mask))
        self.assertFalse(finished.view.feathered_mask.any())
        self.assertTrue(np.array_equal(finished.view.composed_mask, scaled_mask))

    def test_replay_preserves_a_hand_passing_in_front_of_the_vanished_target(self) -> None:
        target_mask = _rectangle_mask(250, 400, 250, 400)
        frame = _paint(_target_frame(0, target_mask), (slice(300, 460), slice(592, 608)))

        rendered = _vanish(frame, target_mask, _observation(_front_hand(0.47)))

        self.assertTrue(np.all(rendered.frame.bgr[350, 600] == 150))
        self.assertTrue(np.all(rendered.frame.bgr[350, 700] == 20))
        assert rendered.view.hand_protection_mask is not None
        assert rendered.view.protected_vanish_mask is not None
        self.assertTrue(rendered.view.hand_protection_mask[350, 600])
        self.assertFalse(rendered.view.protected_vanish_mask[350, 600])
        self.assertTrue(rendered.view.protected_vanish_mask[350, 700])

    def test_replay_preserves_two_visible_hands_without_erasing_the_gap_between_them(self) -> None:
        target_mask = _rectangle_mask(250, 400, 250, 400)
        frame = _paint(
            _target_frame(0, target_mask),
            (slice(300, 460), slice(512, 528)),
            (slice(300, 460), slice(672, 688)),
        )

        rendered = _vanish(
            frame,
            target_mask,
            _observation(_front_hand(0.405, hand_id=1), _front_hand(0.53, hand_id=2)),
        )

        self.assertTrue(np.all(rendered.frame.bgr[350, 520] == 150))
        self.assertTrue(np.all(rendered.frame.bgr[350, 680] == 150))
        self.assertTrue(np.all(rendered.frame.bgr[350, 600] == 20))

    def test_replay_gripping_target_does_not_restore_target_between_fingers(self) -> None:
        target_mask = _rectangle_mask(250, 400, 250, 400)
        frame = _paint(
            _target_frame(0, target_mask),
            (slice(300, 460), slice(542, 558)),
            (slice(300, 460), slice(682, 698)),
        )

        rendered = _vanish(frame, target_mask, _observation(_gripping_hand()))

        self.assertTrue(np.all(rendered.frame.bgr[350, 550] == 150))
        self.assertTrue(np.all(rendered.frame.bgr[350, 690] == 150))
        self.assertTrue(np.all(rendered.frame.bgr[350, 620] == 20))

    def test_replay_without_hands_vanishes_the_entire_target(self) -> None:
        target_mask = _rectangle_mask(250, 400, 250, 400)
        frame = _target_frame(0, target_mask)

        rendered = _vanish(frame, target_mask, None)

        self.assertTrue(np.all(rendered.frame.bgr[target_mask] == 20))
        assert rendered.view.hand_protection_mask is not None
        assert rendered.view.protected_vanish_mask is not None
        self.assertFalse(rendered.view.hand_protection_mask.any())
        self.assertTrue(np.array_equal(rendered.view.protected_vanish_mask, target_mask))


def _rectangle_mask(
    top: int, left: int, height: int, width: int
) -> np.ndarray[tuple[int, ...], np.dtype[np.bool_]]:
    mask = np.zeros(CANONICAL_FRAME_SHAPE[:2], dtype=np.bool_)
    mask[top : top + height, left : left + width] = True
    return mask


def _target_frame(
    frame_id: int,
    mask: np.ndarray[tuple[int, ...], np.dtype[np.bool_]],
) -> FramePacket:
    pixels = np.full(CANONICAL_FRAME_SHAPE, 20, dtype=np.uint8)
    pixels[mask] = 200
    pixels[240, 540] = 75
    return FramePacket(frame_id, 1_000_000_000 + frame_id * 100_000_000, pixels)


def _paint(
    frame: FramePacket,
    *regions: tuple[slice, slice],
) -> FramePacket:
    pixels = frame.bgr.copy()
    for region in regions:
        pixels[region] = 150
    return FramePacket(frame.frame_id, frame.captured_at_ns, pixels)


def _tracking(
    frame: FramePacket,
    mask: np.ndarray[tuple[int, ...], np.dtype[np.bool_]],
) -> TargetTrackingView:
    return TargetTrackingView(
        phase=TargetTrackingPhase.TRACKING,
        configuration=TargetTrackingConfig(),
        target_id="target-1",
        result=MaskResult(
            "target-1",
            frame.frame_id,
            frame.captured_at_ns,
            mask,
            0.9,
            2.0,
        ),
        result_frame=frame,
        failure_reason=None,
        dropped_frames=0,
    )


def _vanish(
    frame: FramePacket,
    target_mask: np.ndarray[tuple[int, ...], np.dtype[np.bool_]],
    hand_observation: HandObservation | None,
) -> VanishRender:
    clean_plate = CleanPlate(
        np.full(CANONICAL_FRAME_SHAPE, 20, dtype=np.uint8),
        CalibrationMeasurements(0.0, 100.0, 0.0),
    )
    coordinator = VanishCoordinator(
        VanishConfig(
            dissolve_duration_ms=1,
            compositor=CompositorConfig(mask_expansion_px=0, edge_feather_px=0),
        )
    )
    coordinator.render(
        frame,
        _tracking(frame, target_mask),
        clean_plate,
        presented_at_ns=0,
        hand_observation=hand_observation,
    )
    rendered = coordinator.render(
        frame,
        _tracking(frame, target_mask),
        clean_plate,
        presented_at_ns=1_000_000,
        hand_observation=hand_observation,
    )
    assert rendered is not None
    return rendered


def _vanished_coordinator(
    *,
    cooldown_ms: float = 5,
) -> tuple[VanishCoordinator, CleanPlate, np.ndarray[tuple[int, ...], np.dtype[np.bool_]]]:
    target_mask = _rectangle_mask(300, 500, 100, 120)
    clean_plate = CleanPlate(
        np.full(CANONICAL_FRAME_SHAPE, 20, dtype=np.uint8),
        CalibrationMeasurements(0.0, 100.0, 0.0),
    )
    coordinator = VanishCoordinator(
        VanishConfig(
            dissolve_duration_ms=1,
            compositor=CompositorConfig(mask_expansion_px=0, edge_feather_px=0),
            reveal=RevealGestureConfig(
                post_vanish_cooldown_ms=cooldown_ms,
                minimum_side_to_side_amplitude_px=200,
                minimum_direction_delta_px=40,
                required_direction_reversals=2,
            ),
        )
    )
    for frame_id in range(2):
        frame = _target_frame(frame_id, target_mask)
        coordinator.render(
            frame,
            _tracking(frame, target_mask),
            clean_plate,
            presented_at_ns=frame_id * 1_000_000,
        )
    return coordinator, clean_plate, target_mask


def _reveal_requests(coordinator: VanishCoordinator) -> list[RevealGestureRequest]:
    return [event for event in coordinator.events if isinstance(event, RevealGestureRequest)]


def _observation(*hands: ObservedHand) -> HandObservation:
    return HandObservation(
        source_frame_id=0,
        source_captured_at_ns=1_000_000_000,
        observed_at_ns=1_000_000_001,
        hands=hands,
    )


def _observation_for(frame: FramePacket, *hands: ObservedHand) -> HandObservation:
    return HandObservation(
        source_frame_id=frame.frame_id,
        source_captured_at_ns=frame.captured_at_ns,
        observed_at_ns=frame.captured_at_ns + 1,
        hands=hands,
    )


def _wave_hand(
    x: float,
    *,
    hand_id: int = 1,
    y: float = 0.10,
    pinching: bool = False,
) -> ObservedHand:
    landmarks = tuple(NormalizedLandmark(x, y, 0.0) for _ in range(21))
    return ObservedHand(
        hand_id=HandIdentity(hand_id),
        handedness=Handedness.LEFT,
        handedness_score=0.99,
        landmarks=landmarks,
        pinch_ratio=0.8,
        pinching=pinching,
        open_palm=True,
    )


def _front_hand(x: float, *, hand_id: int = 1) -> ObservedHand:
    landmarks = [NormalizedLandmark(x, 0.68, 0.0) for _ in range(21)]
    for index, y in zip((5, 6, 7, 8), (0.40, 0.46, 0.53, 0.63), strict=True):
        landmarks[index] = NormalizedLandmark(x, y, 0.0)
    return _hand(landmarks, hand_id=hand_id)


def _gripping_hand() -> ObservedHand:
    landmarks = [NormalizedLandmark(0.49, 0.68, 0.0) for _ in range(21)]
    for index, x, y in (
        (1, 0.43, 0.42),
        (2, 0.43, 0.48),
        (3, 0.43, 0.54),
        (4, 0.43, 0.63),
        (5, 0.54, 0.40),
        (6, 0.54, 0.46),
        (7, 0.54, 0.53),
        (8, 0.54, 0.63),
    ):
        landmarks[index] = NormalizedLandmark(x, y, 0.0)
    return _hand(landmarks)


def _hand(landmarks: list[NormalizedLandmark], *, hand_id: int = 1) -> ObservedHand:
    return ObservedHand(
        hand_id=HandIdentity(hand_id),
        handedness=Handedness.LEFT,
        handedness_score=0.99,
        landmarks=tuple(landmarks),
        pinch_ratio=0.8,
        pinching=False,
        open_palm=False,
    )


if __name__ == "__main__":
    unittest.main()
