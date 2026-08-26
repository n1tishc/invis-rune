from __future__ import annotations

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from numpy.typing import NDArray
from PIL import Image

from magicians_eraser.calibration import (
    CalibrationConfig,
    CleanPlateCalibration,
    ResetRequested,
    SessionState,
)
from magicians_eraser.camera_session import CameraCommand, CameraSessionConfig
from magicians_eraser.compositor import CompositorConfig
from magicians_eraser.hand_observation import (
    Handedness,
    HandIdentity,
    HandObservation,
    NormalizedLandmark,
    ObservedHand,
)
from magicians_eraser.lasso import LassoCompleted, LassoConfig
from magicians_eraser.recording import DevelopmentFixtureSource
from magicians_eraser.session_replay import (
    ReplayScript,
    ReplayTemporalResult,
    run_complete_camera_replay,
)
from magicians_eraser.target_acquisition import (
    TargetAcquisitionConfig,
    TargetMaskAccepted,
)
from magicians_eraser.target_tracking import TargetInitialized
from magicians_eraser.temporal import FramePacket, MaskCandidate
from magicians_eraser.vanish import TrackingLossConfig, VanishCompleted, VanishConfig


class CompleteSessionReplayTests(unittest.TestCase):
    def test_replay_runs_recorded_frames_through_live_coordinator_without_persisting(
        self,
    ) -> None:
        with TemporaryDirectory() as temporary_directory:
            workspace = Path(temporary_directory)
            fixture = _write_development_fixture(
                workspace / "private-fixture",
                tuple(_frame(frame_id) for frame_id in range(5)),
            )
            files_before = tuple(
                sorted(path.relative_to(workspace) for path in workspace.rglob("*"))
            )

            replay = run_complete_camera_replay(
                fixture,
                ReplayScript(commands_by_presented_frame={0: (CameraCommand.CAPTURE_CLEAN_PLATE,)}),
                configuration=CameraSessionConfig(
                    handoff_poll_seconds=0.001,
                    calibration=CalibrationConfig(
                        burst_size=3,
                        maximum_motion_score=0,
                        minimum_sharpness_score=0,
                        maximum_exposure_range=0,
                    ),
                ),
            )

            self.assertIs(replay.result.session_state, SessionState.READY)
            self.assertEqual(replay.result.displayed_frames, 5)
            self.assertEqual(len(replay.rendered_frames), 5)
            self.assertEqual(len(replay.diagnostics), 5)
            self.assertIn("Capturing Clean Plate 1/3 — hold still", replay.presentation_messages)
            self.assertEqual(
                tuple(sorted(path.relative_to(workspace) for path in workspace.rglob("*"))),
                files_before,
            )
            self.assertTrue(replay.cleanup.source_closed)
            self.assertTrue(replay.cleanup.display_closed)
            self.assertTrue(replay.cleanup.hand_observer_closed)

    def test_replay_reset_discards_the_calibrated_scene_and_closes_every_adapter(self) -> None:
        frames = tuple(_frame(frame_id) for frame_id in range(6))
        fixture = DevelopmentFixtureSource(
            fixture_directory=Path("/private-fixture"),
            camera_metadata={"capture_resolution": [1280, 720]},
            frames=frames,
            clean_plates=(),
            commands=(),
        )

        replay = run_complete_camera_replay(
            fixture,
            ReplayScript(
                commands_by_presented_frame={1: (CameraCommand.RESET_SESSION,)},
                temporal_results_by_frame={
                    0: ReplayTemporalResult(
                        frame_id=0,
                        mask=np.zeros((720, 1280), dtype=np.bool_),
                    )
                },
            ),
            calibration=_ready_calibration(frames),
        )

        self.assertFalse(replay.result.target_selection_available)
        self.assertIsNone(replay.result.clean_plate)
        self.assertTrue(any(isinstance(event, ResetRequested) for event in replay.result.events))
        self.assertTrue(replay.cleanup.source_closed)
        self.assertTrue(replay.cleanup.display_closed)
        self.assertTrue(replay.cleanup.hand_observer_closed)
        self.assertTrue(replay.cleanup.temporal_segmenter_closed)

    def test_repeated_replays_keep_lifecycle_and_timing_outcomes_equivalent(self) -> None:
        fixture = DevelopmentFixtureSource(
            fixture_directory=Path("/private-fixture"),
            camera_metadata={"capture_resolution": [1280, 720]},
            frames=tuple(_frame(frame_id) for frame_id in range(5)),
            clean_plates=(),
            commands=(),
        )
        configuration = CameraSessionConfig(
            handoff_poll_seconds=0.001,
            calibration=CalibrationConfig(
                burst_size=3,
                maximum_motion_score=0,
                minimum_sharpness_score=0,
                maximum_exposure_range=0,
            ),
        )
        script = ReplayScript(commands_by_presented_frame={0: (CameraCommand.CAPTURE_CLEAN_PLATE,)})

        first = run_complete_camera_replay(fixture, script, configuration=configuration)
        second = run_complete_camera_replay(fixture, script, configuration=configuration)

        self.assertEqual(
            tuple(type(event) for event in first.result.events),
            tuple(type(event) for event in second.result.events),
        )
        self.assertEqual(first.result.displayed_frames, second.result.displayed_frames)
        self.assertEqual(
            first.result.capture_interval_p50_ms, second.result.capture_interval_p50_ms
        )
        self.assertEqual(
            first.result.display_interval_p50_ms, second.result.display_interval_p50_ms
        )
        self.assertEqual(
            first.result.dropped_tracking_frames, second.result.dropped_tracking_frames
        )

    def test_replay_scripts_hands_and_temporal_results_through_vanish(self) -> None:
        target_mask = np.zeros((720, 1280), dtype=np.bool_)
        target_mask[250:500, 400:800] = True
        frames = tuple(_target_frame(frame_id, target_mask) for frame_id in range(32))
        fixture = DevelopmentFixtureSource(
            fixture_directory=Path("/private-fixture"),
            camera_metadata={"capture_resolution": [1280, 720]},
            frames=frames,
            clean_plates=(),
            commands=(),
        )
        owner = HandIdentity(1)
        observations = {
            frame_id: _observation(frame, _hand(owner, x, y, pinching=pinching))
            for frame_id, (x, y, pinching) in {
                12: (0.2, 0.2, True),
                13: (0.8, 0.2, True),
                14: (0.8, 0.8, True),
                15: (0.2, 0.8, False),
            }.items()
            for frame in (frames[frame_id],)
        }
        observations.update(
            {frame_id: _observation(frames[frame_id]) for frame_id in range(16, len(frames))}
        )
        replay = run_complete_camera_replay(
            fixture,
            ReplayScript(
                commands_by_presented_frame={4: (CameraCommand.TOGGLE_DEBUG,)},
                hand_observations_by_frame=observations,
                proposals_by_frame={
                    frame_id: (MaskCandidate(target_mask, 0.99),)
                    for frame_id in range(15, len(frames))
                },
                temporal_results_by_frame={
                    frame_id: _temporal_result(frame_id, target_mask)
                    for frame_id in range(15, len(frames))
                },
            ),
            configuration=CameraSessionConfig(
                handoff_poll_seconds=0.001,
                calibration=CalibrationConfig(
                    burst_size=3,
                    maximum_motion_score=0,
                    minimum_sharpness_score=0,
                    maximum_exposure_range=0,
                ),
                lasso=LassoConfig(
                    sample_distance=0.05,
                    minimum_duration_ms=20.0,
                    minimum_path_length=0.5,
                    minimum_area=0.05,
                ),
                target_acquisition=TargetAcquisitionConfig(stability_frame_count=2),
                vanish=VanishConfig(
                    dissolve_duration_ms=1,
                    compositor=CompositorConfig(mask_expansion_px=0, edge_feather_px=0),
                    tracking_loss=TrackingLossConfig(maximum_result_age_ms=1_000_000_000),
                ),
            ),
            calibration=_ready_calibration(frames),
        )

        self.assertTrue(
            any(isinstance(event, LassoCompleted) for event in replay.result.lasso_events),
            replay.result,
        )
        self.assertTrue(
            any(
                isinstance(event, TargetMaskAccepted)
                for event in replay.result.target_acquisition_events
            ),
            replay.result.target_acquisition_events,
        )
        self.assertTrue(
            any(
                isinstance(event, TargetInitialized)
                for event in replay.result.target_tracking_events
            )
        )
        self.assertTrue(
            any(isinstance(event, VanishCompleted) for event in replay.result.vanish_events),
            replay.result.vanish_events,
        )
        self.assertTrue(replay.debug_frames)
        self.assertTrue(replay.cleanup.temporal_segmenter_closed)


def _frame(frame_id: int) -> FramePacket:
    pixels = np.full((720, 1280, 3), 80, dtype=np.uint8)
    pixels[200:300, 500:620] = 200
    return FramePacket(
        frame_id=frame_id,
        captured_at_ns=1_000_000_000 + frame_id * 100_000_000,
        bgr=pixels,
    )


def _target_frame(frame_id: int, target_mask: NDArray[np.bool_]) -> FramePacket:
    pixels = np.full((720, 1280, 3), 80, dtype=np.uint8)
    pixels[target_mask] = 200
    return FramePacket(
        frame_id=frame_id,
        captured_at_ns=1_000_000_000 + frame_id * 100_000_000,
        bgr=pixels,
    )


def _ready_calibration(frames: tuple[FramePacket, ...]) -> CleanPlateCalibration:
    calibration = CleanPlateCalibration(
        CalibrationConfig(
            burst_size=3,
            maximum_motion_score=0,
            minimum_sharpness_score=0,
            maximum_exposure_range=0,
        )
    )
    calibration.request_capture()
    for frame in frames[:3]:
        calibration.observe(frame)
    calibration.close()
    return calibration


def _temporal_result(frame_id: int, target_mask: NDArray[np.bool_]) -> ReplayTemporalResult:
    return ReplayTemporalResult(frame_id=frame_id, mask=target_mask, backend_score=0.99)


def _observation(frame: FramePacket, *hands: ObservedHand) -> HandObservation:
    return HandObservation(
        source_frame_id=frame.frame_id,
        source_captured_at_ns=frame.captured_at_ns,
        observed_at_ns=frame.captured_at_ns + 1_000_000,
        hands=hands,
    )


def _hand(hand_id: HandIdentity, x: float, y: float, *, pinching: bool) -> ObservedHand:
    return ObservedHand(
        hand_id=hand_id,
        handedness=Handedness.LEFT,
        handedness_score=0.99,
        landmarks=tuple(NormalizedLandmark(x, y, 0.0) for _ in range(21)),
        pinch_ratio=0.2 if pinching else 0.8,
        pinching=pinching,
        open_palm=False,
    )


def _write_development_fixture(
    directory: Path,
    frames: tuple[FramePacket, ...],
) -> DevelopmentFixtureSource:
    frame_directory = directory / "frames"
    frame_directory.mkdir(parents=True)
    entries: list[dict[str, str | int]] = []
    for frame in frames:
        relative_path = Path("frames") / f"{frame.frame_id:010d}.png"
        Image.fromarray(frame.bgr[:, :, ::-1], mode="RGB").save(directory / relative_path)
        entries.append(
            {
                "file": str(relative_path),
                "frame_id": frame.frame_id,
                "captured_at_ns": frame.captured_at_ns,
            }
        )
    (directory / "development-recording.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "kind": "development-camera-fixture",
                "local_only": True,
                "camera": {"capture_resolution": [1280, 720]},
                "frames": entries,
                "clean_plates": [],
                "commands": [],
            }
        ),
        encoding="utf-8",
    )
    return DevelopmentFixtureSource.open(directory)
