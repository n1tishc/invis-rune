from __future__ import annotations

import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np
from PIL import Image

from magicians_eraser.compositor import CleanPlateCompositor, CompositorConfig
from magicians_eraser.compositor_demo import (
    CompositeBenchmarkConfig,
    CompositeFixtureFrame,
    CompositeFixtureSource,
    run_compositor_demo,
    write_compositor_report,
)
from magicians_eraser.compositor_fixture_cli import fixture_main
from magicians_eraser.temporal import FramePacket


class CompositorDemoTests(unittest.TestCase):
    def test_synthetic_fixture_proves_motion_and_writes_images_only_when_requested(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            workspace = Path(temporary_directory)
            fixture = workspace / "fixture"
            rendered_directory = workspace / "rendered"
            report_path = workspace / "report.json"
            self.assertEqual(fixture_main(("--output", str(fixture))), 0)
            source = CompositeFixtureSource.open(fixture)
            fixture_files_before = sorted(path.relative_to(fixture) for path in fixture.rglob("*"))
            source_plate_before = source.clean_plate_bgr.copy()
            source_frames_before = tuple(frame.packet.bgr.copy() for frame in source.frames)
            source_masks_before = tuple(frame.target_mask.copy() for frame in source.frames)

            compositor = CleanPlateCompositor(
                source.clean_plate_bgr,
                CompositorConfig(mask_expansion_px=2, edge_feather_px=2),
            )
            report = run_compositor_demo(
                source,
                compositor,
                CompositeBenchmarkConfig(
                    session_id="integration-cube",
                    iterations=4,
                    minimum_duration_seconds=0,
                    minimum_fps=0.01,
                ),
                _ConstantMemory(),
                development_output=rendered_directory,
            )
            write_compositor_report(report, report_path)

            self.assertEqual(report.status, "qualified")
            self.assertEqual(
                report.motions,
                ("stationary", "translation", "rotation", "scale"),
            )
            self.assertEqual(report.input_resolution, (1280, 720))
            self.assertEqual(report.process_memory_growth_bytes, 0)
            self.assertEqual(report.steady_state_memory_growth_bytes, 0)
            self.assertFalse(compositor.is_ready)
            self.assertEqual(len(list(rendered_directory.glob("*.png"))), 4)
            for fixture_frame in source.frames:
                rendered = np.asarray(
                    Image.open(
                        rendered_directory / f"{fixture_frame.packet.frame_id:010d}.png"
                    ).convert("RGB"),
                    dtype=np.uint8,
                )[:, :, ::-1]
                self.assertTrue(
                    np.array_equal(
                        rendered[fixture_frame.target_mask],
                        source.clean_plate_bgr[fixture_frame.target_mask],
                    )
                )
                self.assertTrue(np.array_equal(rendered, source.clean_plate_bgr))

            document = json.loads(report_path.read_text(encoding="utf-8"))
            self.assertEqual(document["schema_version"], 1)
            self.assertEqual(document["fixture_id"], source.fixture_id)
            self.assertIn("p95", document["composite_ms"])
            self.assertEqual(
                sorted(path.relative_to(fixture) for path in fixture.rglob("*")),
                fixture_files_before,
            )
            self.assertTrue(np.array_equal(source.clean_plate_bgr, source_plate_before))
            self.assertTrue(
                all(
                    np.array_equal(frame.packet.bgr, before)
                    for frame, before in zip(source.frames, source_frames_before, strict=True)
                )
            )
            self.assertTrue(
                all(
                    np.array_equal(frame.target_mask, before)
                    for frame, before in zip(source.frames, source_masks_before, strict=True)
                )
            )

    def test_fixture_rejects_a_mask_in_the_wrong_coordinate_space(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            fixture = Path(temporary_directory) / "fixture"
            self.assertEqual(fixture_main(("--output", str(fixture))), 0)
            Image.new("L", (640, 360), 255).save(fixture / "masks" / "000000.png")

            with self.assertRaisesRegex(ValueError, "mask shape"):
                CompositeFixtureSource.open(fixture)

    def test_motion_labels_cannot_qualify_identical_masks(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            fixture = Path(temporary_directory) / "fixture"
            self.assertEqual(fixture_main(("--output", str(fixture))), 0)
            stationary = Image.open(fixture / "masks" / "000000.png").copy()
            for index in range(1, 4):
                stationary.save(fixture / "masks" / f"{index:06d}.png")
            source = CompositeFixtureSource.open(fixture)

            report = run_compositor_demo(
                source,
                CleanPlateCompositor(source.clean_plate_bgr),
                CompositeBenchmarkConfig(
                    session_id="false-motion-labels",
                    iterations=4,
                    minimum_duration_seconds=0,
                    minimum_fps=0.01,
                ),
                _ConstantMemory(),
            )

            self.assertEqual(report.status, "blocked")
            self.assertTrue(any("translation mask" in item for item in report.blockers))
            self.assertTrue(any("rotation mask" in item for item in report.blockers))
            self.assertTrue(any("scale mask" in item for item in report.blockers))

    def test_coordinator_applies_a_feathered_edge_and_preserves_distant_pixels(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            workspace = Path(temporary_directory)
            fixture = workspace / "fixture"
            self.assertEqual(fixture_main(("--output", str(fixture))), 0)
            source = CompositeFixtureSource.open(fixture)
            first = source.frames[0]
            y_coordinates, x_coordinates = np.nonzero(first.target_mask)
            edge_x = int(np.median(x_coordinates))
            edge_y = int(np.min(y_coordinates))
            feather_y = edge_y - 1
            distant_y = edge_y - 8
            live = first.packet.bgr.copy()
            live[feather_y, edge_x] = np.array([255, 255, 255], dtype=np.uint8)
            live[distant_y, edge_x] = np.array([255, 255, 255], dtype=np.uint8)
            contrasted = CompositeFixtureFrame(
                FramePacket(first.packet.frame_id, first.packet.captured_at_ns, live),
                first.target_mask,
                first.motion,
            )
            contrasted_source = replace(source, frames=(contrasted, *source.frames[1:]))
            rendered_directory = workspace / "rendered"

            run_compositor_demo(
                contrasted_source,
                CleanPlateCompositor(
                    source.clean_plate_bgr,
                    CompositorConfig(mask_expansion_px=0, edge_feather_px=3),
                ),
                CompositeBenchmarkConfig(
                    session_id="coordinator-feather",
                    iterations=4,
                    minimum_duration_seconds=0,
                    minimum_fps=0.01,
                ),
                _ConstantMemory(),
                development_output=rendered_directory,
            )
            rendered = np.asarray(
                Image.open(rendered_directory / "0000000000.png").convert("RGB"),
                dtype=np.uint8,
            )[:, :, ::-1]
            plate_pixel = source.clean_plate_bgr[feather_y, edge_x]

            self.assertTrue(np.all(rendered[feather_y, edge_x] < 255))
            self.assertTrue(np.all(rendered[feather_y, edge_x] > plate_pixel))
            self.assertTrue(np.all(rendered[distant_y, edge_x] == 255))

    def test_fixture_rejects_frame_and_clean_plate_coordinate_mismatches(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            workspace = Path(temporary_directory)
            frame_fixture = workspace / "bad-frame"
            plate_fixture = workspace / "bad-plate"
            self.assertEqual(fixture_main(("--output", str(frame_fixture))), 0)
            self.assertEqual(fixture_main(("--output", str(plate_fixture))), 0)
            Image.new("RGB", (640, 360), "black").save(frame_fixture / "frames" / "000000.png")
            Image.new("RGB", (640, 360), "black").save(plate_fixture / "clean_plate.png")

            with self.assertRaisesRegex(ValueError, "000000.png must be 1280x720"):
                CompositeFixtureSource.open(frame_fixture)
            with self.assertRaisesRegex(ValueError, "clean_plate.png must be 1280x720"):
                CompositeFixtureSource.open(plate_fixture)


class _ConstantMemory:
    def current_process_bytes(self) -> int:
        return 64 * 1024 * 1024


if __name__ == "__main__":
    unittest.main()
