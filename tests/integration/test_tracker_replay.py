from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from PIL import Image

from magicians_eraser.recording import RecordedFrameSource
from magicians_eraser.replay import run_recorded_demo
from magicians_eraser.temporal import TargetPrompt, TemporalContractError
from magicians_eraser.trackers.edgetam import (
    BackendCandidate,
    BackendMask,
    EdgeTAMRecordedSegmenter,
    SegmenterStateError,
)


class TrackerReplayTests(unittest.TestCase):
    def test_recording_supplies_timestamped_frames_and_initial_target_mask(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            fixture = Path(temporary_directory)
            frames = fixture / "frames"
            frames.mkdir()
            Image.fromarray(
                np.array(
                    [
                        [[255, 0, 0], [0, 255, 0]],
                        [[0, 0, 255], [255, 255, 255]],
                    ],
                    dtype=np.uint8,
                ),
                mode="RGB",
            ).save(frames / "000000.jpg", quality=100, subsampling=0)
            Image.fromarray(np.array([[0, 255], [0, 255]], dtype=np.uint8), mode="L").save(
                fixture / "initial_mask.png"
            )
            (fixture / "recording.json").write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "fixture_id": "red-block",
                        "target_id": "target-book",
                        "initial_mask": "initial_mask.png",
                        "frames": [
                            {
                                "file": "frames/000000.jpg",
                                "frame_id": 41,
                                "captured_at_ns": 9_000_000,
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            files_before = sorted(path.relative_to(fixture) for path in fixture.rglob("*"))

            source = RecordedFrameSource.open(fixture)
            packet = source.frames[0]

            self.assertEqual(source.fixture_id, "red-block")
            self.assertEqual(source.target_id, "target-book")
            self.assertEqual(packet.frame_id, 41)
            self.assertEqual(packet.captured_at_ns, 9_000_000)
            self.assertEqual(packet.bgr.shape, (2, 2, 3))
            self.assertTrue(np.array_equal(source.initial_mask, [[False, True], [False, True]]))
            self.assertFalse(packet.bgr.flags.writeable)
            self.assertFalse(source.initial_mask.flags.writeable)
            self.assertEqual(
                sorted(path.relative_to(fixture) for path in fixture.rglob("*")), files_before
            )

    def test_recording_rejects_unlisted_frames_that_would_misalign_edgetam(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            fixture = Path(temporary_directory)
            self._write_three_frame_recording(fixture)
            Image.new("RGB", (6, 4), "black").save(fixture / "frames" / "000099.jpg")

            with self.assertRaisesRegex(ValueError, "exactly match"):
                RecordedFrameSource.open(fixture)

    def test_edgetam_adapter_returns_aligned_application_values_and_resets_identity(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            fixture = Path(temporary_directory)
            source = self._write_three_frame_recording(fixture)
            runtime = _ScriptedEdgeTAMRuntime(
                initialization=np.array([[1, 0, 0], [1, 0, 0]], dtype=np.float32),
                tracks=(
                    np.zeros((2, 3), dtype=np.float32),
                    np.array([[0, 0, 1], [0, 0, 1]], dtype=np.float32),
                ),
                second_initialization=np.array([[0, 0, 1], [0, 0, 1]], dtype=np.float32),
                second_tracks=(
                    np.array([[0, 1, 0], [0, 1, 0]], dtype=np.float32),
                    np.array([[1, 0, 0], [1, 0, 0]], dtype=np.float32),
                ),
            )

            segmenter = EdgeTAMRecordedSegmenter(source, runtime)
            initialized = segmenter.initialize(source.frames[0], "target-book", source.initial_mask)
            occluded = segmenter.track(source.frames[1])
            recovered = segmenter.track(source.frames[2])

            self.assertEqual(
                (
                    initialized.target_id,
                    initialized.frame_id,
                    initialized.captured_at_ns,
                    initialized.backend_score,
                ),
                ("target-book", 100, 1_000_000_000, 0.91),
            )
            self.assertTrue(
                np.array_equal(
                    initialized.mask,
                    [
                        [True, True, False, False, False, False],
                        [True, True, False, False, False, False],
                        [True, True, False, False, False, False],
                        [True, True, False, False, False, False],
                    ],
                )
            )
            self.assertFalse(occluded.mask.any())
            self.assertEqual(occluded.captured_at_ns - initialized.captured_at_ns, 250_000_000)
            self.assertTrue(recovered.mask[:, 4:].all())
            self.assertGreaterEqual(recovered.inference_ms, 0.0)
            self.assertFalse(recovered.mask.flags.writeable)

            segmenter.reset()
            second_initial_mask = np.zeros((4, 6), dtype=np.bool_)
            second_initial_mask[:, 4:] = True
            second_run = segmenter.initialize(source.frames[0], "target-mug", second_initial_mask)
            second_tracked = segmenter.track(source.frames[1])
            self.assertEqual(second_run.target_id, "target-mug")
            self.assertTrue(second_run.mask[:, 4:].all())
            self.assertFalse(second_run.mask[:, :2].any())
            self.assertTrue(second_tracked.mask[:, 2:4].all())
            self.assertFalse(second_tracked.mask[:, :2].any())

            segmenter.close()
            with self.assertRaisesRegex(SegmenterStateError, "closed"):
                segmenter.track(source.frames[1])

    def test_edgetam_proposal_returns_only_application_owned_candidates(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            source = self._write_three_frame_recording(Path(temporary_directory))
            runtime = _ScriptedEdgeTAMRuntime(
                initialization=np.ones((2, 3), dtype=np.float32),
                tracks=(),
                proposals=(
                    BackendCandidate(np.array([[0, 1, 1], [0, 1, 1]], dtype=np.float32), 0.84),
                ),
            )
            points = np.array([[3.0, 2.0]], dtype=np.float32)
            labels = np.array([1], dtype=np.int8)
            prompt = TargetPrompt(
                points_xy=points,
                point_labels=labels,
                box_xyxy=np.array([2.0, 0.0, 5.0, 4.0], dtype=np.float32),
            )
            points[0, 0] = 0.0
            labels[0] = 0

            candidates = EdgeTAMRecordedSegmenter(source, runtime).propose(source.frames[0], prompt)

            self.assertTrue(np.array_equal(prompt.points_xy, [[3.0, 2.0]]))
            self.assertTrue(np.array_equal(prompt.point_labels, [1]))
            self.assertFalse(prompt.points_xy.flags.writeable)
            self.assertFalse(prompt.point_labels.flags.writeable)
            self.assertEqual(len(candidates), 1)
            self.assertEqual(candidates[0].backend_score, 0.84)
            self.assertEqual(candidates[0].mask.shape, (4, 6))
            self.assertTrue(candidates[0].mask[:, 2:].all())

    def test_edgetam_adapter_rejects_a_backend_identity_change(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            source = self._write_three_frame_recording(Path(temporary_directory))
            runtime = _ScriptedEdgeTAMRuntime(
                initialization=np.ones((2, 3), dtype=np.float32),
                tracks=(),
                initialization_target_id="wrong-target",
            )

            with self.assertRaisesRegex(TemporalContractError, "wrong-target"):
                EdgeTAMRecordedSegmenter(source, runtime).initialize(
                    source.frames[0], "target-book", source.initial_mask
                )

    def test_edgetam_load_refuses_missing_local_inputs_without_writing(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            workspace = Path(temporary_directory)
            source = self._write_three_frame_recording(workspace / "recording")
            checkpoint = workspace / "missing.pt"
            config = workspace / "missing.yaml"
            files_before = sorted(path.relative_to(workspace) for path in workspace.rglob("*"))

            with self.assertRaisesRegex(FileNotFoundError, "EdgeTAM checkpoint"):
                EdgeTAMRecordedSegmenter.load(
                    source,
                    checkpoint_path=checkpoint,
                    config_path=config,
                    device="cpu",
                )

            self.assertEqual(
                sorted(path.relative_to(workspace) for path in workspace.rglob("*")), files_before
            )

    def test_recorded_demo_writes_visible_overlays_only_to_explicit_output(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            workspace = Path(temporary_directory)
            fixture = workspace / "recording"
            source = self._write_three_frame_recording(fixture)
            source_files_before = sorted(path.relative_to(fixture) for path in fixture.rglob("*"))
            runtime = _ScriptedEdgeTAMRuntime(
                initialization=np.array([[1, 0, 0], [1, 0, 0]], dtype=np.float32),
                tracks=(
                    np.zeros((2, 3), dtype=np.float32),
                    np.array([[0, 0, 1], [0, 0, 1]], dtype=np.float32),
                ),
            )
            segmenter = EdgeTAMRecordedSegmenter(source, runtime)
            output = workspace / "overlay"

            report = run_recorded_demo(source, segmenter, output)

            self.assertEqual(report.fixture_id, "motion-with-brief-occlusion")
            self.assertEqual(report.target_id, "target-book")
            self.assertEqual([result.frame_id for result in report.results], [100, 101, 102])
            self.assertEqual(
                sorted(path.name for path in output.iterdir()),
                ["0000000100.png", "0000000101.png", "0000000102.png", "results.json"],
            )
            overlay = np.asarray(Image.open(output / "0000000100.png").convert("RGB"))
            original = source.frames[0].bgr[:, :, ::-1]
            self.assertFalse(np.array_equal(overlay[:, :2], original[:, :2]))
            self.assertTrue(np.array_equal(overlay[:, 2:], original[:, 2:]))
            self.assertEqual(
                sorted(path.relative_to(fixture) for path in fixture.rglob("*")),
                source_files_before,
            )
            with self.assertRaisesRegex(SegmenterStateError, "closed"):
                segmenter.track(source.frames[1])

    @staticmethod
    def _write_three_frame_recording(fixture: Path) -> RecordedFrameSource:
        frames = fixture / "frames"
        frames.mkdir(parents=True)
        for index in range(3):
            rgb = np.full((4, 6, 3), 40 + index, dtype=np.uint8)
            Image.fromarray(rgb, mode="RGB").save(
                frames / f"{index:06d}.jpg", quality=100, subsampling=0
            )
        Image.fromarray(
            np.array(
                [
                    [255, 255, 0, 0, 0, 0],
                    [255, 255, 0, 0, 0, 0],
                    [255, 255, 0, 0, 0, 0],
                    [255, 255, 0, 0, 0, 0],
                ],
                dtype=np.uint8,
            ),
            mode="L",
        ).save(fixture / "initial_mask.png")
        (fixture / "recording.json").write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "fixture_id": "motion-with-brief-occlusion",
                    "target_id": "target-book",
                    "initial_mask": "initial_mask.png",
                    "frames": [
                        {
                            "file": f"frames/{index:06d}.jpg",
                            "frame_id": 100 + index,
                            "captured_at_ns": 1_000_000_000 + index * 250_000_000,
                        }
                        for index in range(3)
                    ],
                }
            ),
            encoding="utf-8",
        )
        return RecordedFrameSource.open(fixture)


class _ScriptedEdgeTAMRuntime:
    def __init__(
        self,
        *,
        initialization: NDArray[np.float32],
        tracks: tuple[NDArray[np.float32], ...],
        proposals: tuple[BackendCandidate, ...] = (),
        initialization_target_id: str | None = None,
        second_initialization: NDArray[np.float32] | None = None,
        second_tracks: tuple[NDArray[np.float32], ...] | None = None,
    ) -> None:
        self._initialization = initialization
        self._tracks = tracks
        self._proposals = proposals
        self._initialization_target_id = initialization_target_id
        self._second_initialization = second_initialization
        self._second_tracks = second_tracks
        self._target_id = ""
        self._closed = False
        self._run_index = 0

    def propose(self, frame_bgr: NDArray[np.uint8], prompt: TargetPrompt) -> list[BackendCandidate]:
        return list(self._proposals)

    def initialize(self, target_id: str, mask: NDArray[np.bool_]) -> BackendMask:
        self._target_id = target_id
        initialization = self._initialization
        if self._run_index == 1 and self._second_initialization is not None:
            initialization = self._second_initialization
        return BackendMask(
            0,
            self._initialization_target_id or target_id,
            initialization,
            0.91,
        )

    def track(self, frame_index: int) -> BackendMask:
        tracks = self._tracks
        if self._run_index == 1 and self._second_tracks is not None:
            tracks = self._second_tracks
        return BackendMask(frame_index, self._target_id, tracks[frame_index - 1], None)

    def reset(self) -> None:
        self._target_id = ""
        self._run_index += 1

    def close(self) -> None:
        self._closed = True


if __name__ == "__main__":
    unittest.main()
