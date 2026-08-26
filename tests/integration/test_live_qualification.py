from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from magicians_eraser.live_io import (
    LatestFrameSlot,
    OpenCVCamera,
    PreviewDecision,
    TargetSeedSelectionSession,
    binary_target_seed,
)
from magicians_eraser.qualification import (
    LiveQualificationConfig,
    LiveQualificationSession,
    QualificationEnvironment,
    write_qualification_report,
)
from magicians_eraser.temporal import FramePacket, MaskResult, TargetPrompt
from magicians_eraser.trackers.edgetam import BackendCandidate, BackendMask
from magicians_eraser.trackers.edgetam_live import EdgeTAMLiveSegmenter


class LiveQualificationTests(unittest.TestCase):
    def test_target_selection_freezes_a_settled_live_frame_and_its_aligned_mask(self) -> None:
        frames = tuple(
            FramePacket(
                frame_id=index,
                captured_at_ns=1_000_000_000 + index * 33_333_333,
                bgr=np.full((4, 6, 3), brightness, dtype=np.uint8),
            )
            for index, brightness in enumerate((5, 20, 90))
        )
        source = _ScriptedCamera(frames)
        interface = _ScriptedTargetSeedInterface(
            decisions=(
                PreviewDecision.FREEZE,
                PreviewDecision.FREEZE,
                PreviewDecision.FREEZE,
            )
        )

        selection = TargetSeedSelectionSession(
            source,
            interface,
            minimum_preview_frames=3,
        ).select()

        self.assertEqual(interface.previewed_frame_ids, [0, 1, 2])
        self.assertEqual(selection.frame.frame_id, 2)
        self.assertTrue(np.all(selection.frame.bgr == 90))
        self.assertEqual(selection.mask.shape, (4, 6))
        self.assertTrue(selection.mask[1:3, 2:4].all())
        self.assertFalse(selection.mask.flags.writeable)

    def test_mouse_trace_supplies_a_binary_target_seed_without_persisting_it(self) -> None:
        mask = binary_target_seed((5, 7), ((1, 1), (5, 1), (5, 3), (1, 3)))

        self.assertEqual(mask.dtype, np.bool_)
        self.assertEqual(mask.shape, (5, 7))
        self.assertTrue(mask[2, 3])
        self.assertFalse(mask[0, 0])

    def test_latest_frame_slot_discards_superseded_capture_work(self) -> None:
        slot = LatestFrameSlot()
        oldest = FramePacket(
            frame_id=3,
            captured_at_ns=1_000_000_000,
            bgr=np.zeros((2, 2, 3), dtype=np.uint8),
        )
        newest = FramePacket(
            frame_id=4,
            captured_at_ns=1_010_000_000,
            bgr=np.ones((2, 2, 3), dtype=np.uint8),
        )

        slot.publish(oldest)
        slot.publish(newest)

        self.assertIs(slot.receive(), newest)
        self.assertEqual(slot.dropped_frames, 1)

    def test_camera_normalizes_actual_capture_to_one_mirrored_720p_coordinate_space(self) -> None:
        raw = np.zeros((4, 8, 3), dtype=np.uint8)
        raw[:, :4] = (10, 20, 30)
        raw[:, 4:] = (100, 110, 120)
        capture = _ScriptedCapture(raw)

        source = OpenCVCamera(capture, width=4, height=2)
        frame = source.read()

        self.assertIsNotNone(frame)
        assert frame is not None
        self.assertEqual(frame.bgr.shape, (2, 4, 3))
        self.assertTrue(np.all(frame.bgr[:, :2] == (100, 110, 120)))
        self.assertTrue(np.all(frame.bgr[:, 2:] == (10, 20, 30)))
        self.assertEqual(source.capture_resolution, (8, 4))
        self.assertEqual(source.canonical_resolution, (4, 2))
        self.assertFalse(frame.bgr.flags.writeable)

        source.close()
        self.assertTrue(capture.released)

    def test_live_edgetam_adapter_tracks_incremental_frames_in_canonical_coordinates(self) -> None:
        frames = tuple(
            FramePacket(
                frame_id=20 + index,
                captured_at_ns=3_000_000_000 + index * 50_000_000,
                bgr=np.full((4, 6, 3), index, dtype=np.uint8),
            )
            for index in range(3)
        )
        runtime = _ScriptedIncrementalRuntime(
            masks=(
                np.array([[1, 0, 0], [1, 0, 0]], dtype=np.float32),
                np.array([[0, 1, 0], [0, 1, 0]], dtype=np.float32),
                np.array([[0, 0, 1], [0, 0, 1]], dtype=np.float32),
            )
        )
        initial_mask = _target_mask(0)

        segmenter = EdgeTAMLiveSegmenter(runtime)
        proposed = segmenter.propose(
            frames[0],
            TargetPrompt(
                points_xy=np.array([[1.0, 1.0]], dtype=np.float32),
                point_labels=np.array([1], dtype=np.int8),
            ),
        )
        initialized = segmenter.initialize(frames[0], "target-book", initial_mask)
        moved = segmenter.track(frames[1])
        moved_again = segmenter.track(frames[2])

        self.assertTrue(proposed[0].mask[:, :2].all())
        self.assertEqual(proposed[0].backend_score, 0.8)
        self.assertTrue(initialized.mask[:, :2].all())
        self.assertTrue(moved.mask[:, 2:4].all())
        self.assertTrue(moved_again.mask[:, 4:].all())
        self.assertEqual(moved_again.frame_id, 22)
        self.assertEqual(moved_again.captured_at_ns, 3_100_000_000)
        self.assertEqual(segmenter.temporal_memory_frames(), 7)
        self.assertEqual(runtime.received_frame_ids, [20, 21, 22])
        self.assertTrue(all(frame.shape == (4, 6, 3) for frame in runtime.received_frames))

        segmenter.close()
        self.assertTrue(runtime.closed)

    def test_supplied_mask_drives_aligned_overlays_and_a_numerical_report(self) -> None:
        frames = tuple(
            FramePacket(
                frame_id=index,
                captured_at_ns=1_000_000_000 + index * 100_000_000,
                bgr=np.full((4, 6, 3), 30 + index, dtype=np.uint8),
            )
            for index in range(4)
        )
        masks = tuple(_target_mask(column) for column in (0, 1, 2, 3))
        source = _ScriptedCamera(frames[1:])
        tracker = _ScriptedLiveTracker(masks, inference_ms=(80.0, 40.0, 50.0, 60.0))
        display = _CollectingDisplay(
            displayed_at_ns=(1_090_000_000, 1_180_000_000, 1_290_000_000, 1_390_000_000)
        )
        memory = _ScriptedMemory(samples=(400_000_000, 410_000_000, 412_000_000, 411_000_000))
        configuration = LiveQualificationConfig(
            session_id="m2-book-motion",
            target_id="target-book",
            backend="edgetam-pytorch",
            compute_backend="mps",
            inference_resolution=1024,
            run_duration_seconds=0.25,
            required_duration_seconds=0.25,
            warmup_frames=0,
            minimum_displayed_fps=10.0,
            maximum_p95_end_to_end_ms=150.0,
            maximum_memory_growth_bytes=20_000_000,
            temporal_memory_limit_frames=8,
            exercised_motions=("translation", "rotation", "scale", "occlusion"),
            identity_preserved=True,
        )
        environment = QualificationEnvironment(
            model_sha256="abc123",
            backend_revision="edge-revision",
            python_version="3.12.6",
            dependency_versions={"torch": "2.7.1"},
        )

        report = LiveQualificationSession(
            source=source,
            tracker=tracker,
            display=display,
            memory=memory,
            environment=environment,
        ).run(configuration, masks[0], initial_frame=frames[0])

        self.assertEqual(report.status, "qualified")
        self.assertEqual(report.frame_count, 4)
        self.assertEqual(report.warm_start_ms, 80.0)
        self.assertEqual(report.steady_state_inference_ms.p50, 50.0)
        self.assertEqual(report.steady_state_inference_ms.p95, 59.0)
        self.assertEqual(report.end_to_end_ms.p95, 90.0)
        self.assertGreaterEqual(report.displayed_fps, 10.0)
        self.assertEqual(report.peak_process_memory_bytes, 412_000_000)
        self.assertEqual(report.process_memory_growth_bytes, 11_000_000)
        self.assertEqual(report.validation_failures, ())
        self.assertEqual(report.tracking_loss_count, 0)
        self.assertEqual(report.dropped_capture_frames, 0)
        self.assertEqual(report.dropped_inference_frames, 0)
        self.assertIsNone(report.acquisition_retries)
        self.assertIsNone(report.severe_unrelated_region_erasure)
        self.assertEqual(report.peak_temporal_memory_frames, 8)
        self.assertEqual(report.environment, environment)
        self.assertTrue(source.closed)
        self.assertTrue(tracker.closed)
        self.assertTrue(display.closed)
        self.assertEqual([item[0].shape for item in display.presented], [(4, 6, 3)] * 4)
        displayed_masks = [item[1] for item in display.presented]
        self.assertTrue(all(mask is not None for mask in displayed_masks))
        self.assertTrue(
            all(
                mask is not None and np.array_equal(mask, masks[index])
                for index, mask in enumerate(displayed_masks)
            )
        )

        with tempfile.TemporaryDirectory() as temporary_directory:
            output = Path(temporary_directory) / "qualification.json"
            write_qualification_report(report, output)
            written_files = tuple(Path(temporary_directory).iterdir())
            document = json.loads(output.read_text(encoding="utf-8"))

        self.assertEqual(written_files, (output,))
        self.assertEqual(document["schema_version"], 1)
        self.assertEqual(document["session_id"], "m2-book-motion")
        self.assertEqual(document["backend"], "edgetam-pytorch")
        self.assertEqual(document["compute_backend"], "mps")
        self.assertEqual(document["capture_resolution"], [6, 4])
        self.assertEqual(document["display_resolution"], [6, 4])
        self.assertEqual(document["inference_resolution"], [1024, 1024])
        self.assertNotIn("frames", document)
        self.assertNotIn("masks", document)

    def test_occlusion_beyond_grace_records_tracking_loss_and_fails_honestly(self) -> None:
        frames = tuple(
            FramePacket(
                frame_id=index,
                captured_at_ns=2_000_000_000 + timestamp_ms * 1_000_000,
                bgr=np.zeros((4, 6, 3), dtype=np.uint8),
            )
            for index, timestamp_ms in enumerate((0, 200, 450, 701))
        )
        visible = _target_mask(1)
        empty = np.zeros((4, 6), dtype=np.bool_)
        source = _ScriptedCamera(frames)
        tracker = _ScriptedLiveTracker(
            (visible, empty, empty, empty),
            inference_ms=(10.0, 10.0, 10.0, 10.0),
        )
        display = _CollectingDisplay(
            displayed_at_ns=(2_010_000_000, 2_210_000_000, 2_460_000_000, 2_711_000_000)
        )
        configuration = LiveQualificationConfig(
            session_id="m2-mug-occlusion",
            target_id="target-mug",
            backend="edgetam-pytorch",
            compute_backend="mps",
            inference_resolution=1024,
            run_duration_seconds=0.5,
            required_duration_seconds=0.5,
            warmup_frames=0,
            minimum_displayed_fps=1.0,
            maximum_p95_end_to_end_ms=150.0,
            maximum_memory_growth_bytes=20_000_000,
            temporal_memory_limit_frames=8,
            exercised_motions=("translation", "rotation", "scale", "occlusion"),
            identity_preserved=True,
        )

        report = LiveQualificationSession(
            source=source,
            tracker=tracker,
            display=display,
            memory=_ScriptedMemory((100, 100, 100, 100)),
            environment=QualificationEnvironment("digest", "revision", "3.12.6", {}),
        ).run(configuration, visible)

        self.assertEqual(report.status, "blocked")
        self.assertEqual(report.tracking_loss_count, 1)
        self.assertIn("empty Target mask", report.validation_failures)
        self.assertIn("Tracking Loss after 0.5 s occlusion grace", report.blockers)
        self.assertEqual(len(display.presented), 4)
        self.assertIsNone(display.presented[-1][1])
        self.assertTrue(source.closed)
        self.assertTrue(tracker.closed)
        self.assertTrue(display.closed)


def _target_mask(column: int) -> NDArray[np.bool_]:
    mask = np.zeros((4, 6), dtype=np.bool_)
    mask[1:3, column : column + 2] = True
    return mask


class _ScriptedCamera:
    def __init__(self, frames: tuple[FramePacket, ...]) -> None:
        self._frames = iter(frames)
        self.closed = False

    @property
    def capture_resolution(self) -> tuple[int, int]:
        return 6, 4

    @property
    def canonical_resolution(self) -> tuple[int, int]:
        return 6, 4

    def read(self) -> FramePacket | None:
        return next(self._frames, None)

    def close(self) -> None:
        self.closed = True


class _ScriptedTargetSeedInterface:
    def __init__(self, *, decisions: tuple[PreviewDecision, ...]) -> None:
        self._decisions = iter(decisions)
        self.previewed_frame_ids: list[int] = []

    def preview(self, frame: FramePacket, *, can_freeze: bool) -> PreviewDecision:
        self.previewed_frame_ids.append(frame.frame_id)
        return next(self._decisions)

    def trace(self, frame: FramePacket) -> NDArray[np.bool_]:
        mask = np.zeros(frame.bgr.shape[:2], dtype=np.bool_)
        mask[1:3, 2:4] = True
        return mask

    def close(self) -> None:
        pass


class _ScriptedLiveTracker:
    def __init__(
        self,
        masks: tuple[NDArray[np.bool_], ...],
        *,
        inference_ms: tuple[float, ...],
    ) -> None:
        self._masks = masks
        self._inference_ms = inference_ms
        self._index = 0
        self.closed = False

    def initialize(
        self,
        frame: FramePacket,
        target_id: str,
        initial_mask: NDArray[np.bool_],
    ) -> MaskResult:
        return self._result(frame, target_id)

    def track(self, frame: FramePacket) -> MaskResult:
        return self._result(
            frame, "target-book" if frame.captured_at_ns < 2_000_000_000 else "target-mug"
        )

    def temporal_memory_frames(self) -> int:
        return 8

    def close(self) -> None:
        self.closed = True

    def _result(self, frame: FramePacket, target_id: str) -> MaskResult:
        index = self._index
        self._index += 1
        return MaskResult(
            target_id=target_id,
            frame_id=frame.frame_id,
            captured_at_ns=frame.captured_at_ns,
            mask=self._masks[index],
            backend_score=None,
            inference_ms=self._inference_ms[index],
        )


class _CollectingDisplay:
    def __init__(self, *, displayed_at_ns: tuple[int, ...]) -> None:
        self._displayed_at_ns = iter(displayed_at_ns)
        self.presented: list[tuple[NDArray[np.uint8], NDArray[np.bool_] | None]] = []
        self.closed = False

    def present(self, frame: FramePacket, mask: NDArray[np.bool_] | None) -> tuple[bool, int]:
        self.presented.append((frame.bgr, mask))
        return True, next(self._displayed_at_ns)

    def close(self) -> None:
        self.closed = True


class _ScriptedMemory:
    def __init__(self, samples: tuple[int, ...]) -> None:
        self._samples = iter(samples)

    def current_process_bytes(self) -> int:
        return next(self._samples)


class _ScriptedIncrementalRuntime:
    def __init__(self, *, masks: tuple[NDArray[np.float32], ...]) -> None:
        self._masks = masks
        self._target_id = ""
        self.received_frame_ids: list[int] = []
        self.received_frames: list[NDArray[np.uint8]] = []
        self.closed = False

    def propose(
        self,
        frame_bgr: NDArray[np.uint8],
        prompt: TargetPrompt,
    ) -> list[BackendCandidate]:
        del frame_bgr, prompt
        return [BackendCandidate(self._masks[0], 0.8)]

    def initialize(
        self,
        frame: FramePacket,
        target_id: str,
        mask: NDArray[np.bool_],
    ) -> BackendMask:
        self._target_id = target_id
        return self._result(frame, 0)

    def track(self, frame: FramePacket, frame_index: int) -> BackendMask:
        return self._result(frame, frame_index)

    def temporal_memory_frames(self) -> int:
        return 7

    def reset(self) -> None:
        self._target_id = ""

    def close(self) -> None:
        self.closed = True

    def _result(self, frame: FramePacket, frame_index: int) -> BackendMask:
        self.received_frame_ids.append(frame.frame_id)
        self.received_frames.append(frame.bgr)
        return BackendMask(frame_index, self._target_id, self._masks[frame_index], None)


class _ScriptedCapture:
    def __init__(self, frame: NDArray[np.uint8]) -> None:
        self._frame = frame
        self.released = False

    def read(self) -> tuple[bool, NDArray[np.uint8]]:
        return True, self._frame

    def release(self) -> None:
        self.released = True


if __name__ == "__main__":
    unittest.main()
