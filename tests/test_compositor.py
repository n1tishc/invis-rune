from __future__ import annotations

import unittest

import numpy as np

from magicians_eraser.compositor import (
    CANONICAL_FRAME_SHAPE,
    CANONICAL_MASK_SHAPE,
    CleanPlateCompositor,
    CompositorConfig,
    CompositorContractError,
    CompositorStateError,
)


class CleanPlateCompositorTests(unittest.TestCase):
    def test_replaces_only_target_pixels_without_mutating_inputs(self) -> None:
        live = np.full(CANONICAL_FRAME_SHAPE, 210, dtype=np.uint8)
        plate = np.full(CANONICAL_FRAME_SHAPE, 35, dtype=np.uint8)
        mask = np.zeros(CANONICAL_MASK_SHAPE, dtype=np.bool_)
        mask[260:360, 540:740] = True
        original_live = live.copy()
        original_plate = plate.copy()
        original_mask = mask.copy()

        rendered = CleanPlateCompositor(
            plate,
            CompositorConfig(mask_expansion_px=0, edge_feather_px=0),
        ).render(live, mask)

        self.assertTrue(np.array_equal(rendered[mask], plate[mask]))
        self.assertTrue(np.array_equal(rendered[~mask], live[~mask]))
        self.assertTrue(np.array_equal(live, original_live))
        self.assertTrue(np.array_equal(plate, original_plate))
        self.assertTrue(np.array_equal(mask, original_mask))
        self.assertTrue(rendered.flags.writeable)
        self.assertFalse(np.shares_memory(rendered, live))
        self.assertFalse(np.shares_memory(rendered, plate))

    def test_expansion_is_exact_and_feathering_blends_only_the_outer_edge(self) -> None:
        live = np.full(CANONICAL_FRAME_SHAPE, 200, dtype=np.uint8)
        plate = np.zeros(CANONICAL_FRAME_SHAPE, dtype=np.uint8)
        mask = np.zeros(CANONICAL_MASK_SHAPE, dtype=np.bool_)
        mask[300:320, 600:620] = True

        rendered = CleanPlateCompositor(
            plate,
            CompositorConfig(mask_expansion_px=2, edge_feather_px=3),
        ).render(live, mask)

        self.assertTrue(np.all(rendered[300:320, 600:620] == 0))
        self.assertTrue(np.all(rendered[299, 610] == 0))
        self.assertTrue(np.all((rendered[297, 610] > 0) & (rendered[297, 610] < 200)))
        self.assertTrue(np.all(rendered[290, 610] == 200))
        self.assertTrue(np.all(rendered[310, 590] == 200))

    def test_clean_plate_is_frozen_and_reset_is_deterministic(self) -> None:
        live = np.full(CANONICAL_FRAME_SHAPE, 200, dtype=np.uint8)
        plate = np.full(CANONICAL_FRAME_SHAPE, 25, dtype=np.uint8)
        mask = np.zeros(CANONICAL_MASK_SHAPE, dtype=np.bool_)
        mask[100:120, 100:120] = True
        compositor = CleanPlateCompositor(
            plate,
            CompositorConfig(mask_expansion_px=0, edge_feather_px=0),
        )
        plate.fill(99)

        rendered = compositor.render(live, mask)
        self.assertTrue(np.all(rendered[mask] == 25))

        compositor.reset()
        compositor.reset()
        self.assertFalse(compositor.is_ready)
        with self.assertRaisesRegex(CompositorStateError, "reset"):
            compositor.render(live, mask)

    def test_rejects_coordinate_type_and_empty_mask_mismatches(self) -> None:
        frame = np.zeros(CANONICAL_FRAME_SHAPE, dtype=np.uint8)
        mask = np.zeros(CANONICAL_MASK_SHAPE, dtype=np.bool_)
        compositor = CleanPlateCompositor(frame)

        with self.assertRaisesRegex(CompositorContractError, "foreground"):
            compositor.render(frame, mask)
        with self.assertRaisesRegex(CompositorContractError, "uint8 BGR"):
            compositor.render(frame[:-1], np.ones(CANONICAL_MASK_SHAPE, dtype=np.bool_))
        with self.assertRaisesRegex(CompositorContractError, "bool array"):
            compositor.render(frame, np.ones(CANONICAL_MASK_SHAPE, dtype=np.uint8))
        with self.assertRaisesRegex(CompositorContractError, "Clean Plate"):
            CleanPlateCompositor(frame[:, ::-1].copy()[:, :-1])
        with self.assertRaisesRegex(CompositorContractError, "between 0 and 32"):
            CompositorConfig(mask_expansion_px=33)
        with self.assertRaisesRegex(CompositorContractError, "between 0 and 32"):
            CompositorConfig(edge_feather_px=33)


if __name__ == "__main__":
    unittest.main()
