from __future__ import annotations

import unittest

import numpy as np

from magicians_eraser.calibration import CalibrationMeasurements, CleanPlate
from magicians_eraser.compositor import CANONICAL_FRAME_SHAPE, CompositorConfig
from magicians_eraser.target_tracking import (
    TargetTrackingConfig,
    TargetTrackingPhase,
    TargetTrackingView,
)
from magicians_eraser.temporal import FramePacket, MaskResult
from magicians_eraser.vanish import VanishConfig, VanishCoordinator, VanishPhase


class VanishCoordinatorTests(unittest.TestCase):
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


if __name__ == "__main__":
    unittest.main()
