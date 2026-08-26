from __future__ import annotations

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import cast

import numpy as np
from numpy.typing import NDArray

from magicians_eraser.basic_acceptance import (
    BASIC_TARGETS,
    BasicTrialObservation,
    build_basic_acceptance_report,
    evaluate_basic_trial,
    load_basic_acceptance_report,
    run_basic_trial,
    write_basic_acceptance_report,
)
from magicians_eraser.calibration import (
    CalibrationMeasurements,
    CleanPlate,
    CleanPlateCaptured,
    SessionState,
)
from magicians_eraser.camera_session import (
    CameraSessionConfig,
    CameraSessionResult,
    StageTimings,
    TimingSummary,
)
from magicians_eraser.lasso import LassoCandidate, LassoCompleted
from magicians_eraser.target_acquisition import (
    TargetAcquisitionInput,
    TargetMaskAccepted,
    TargetMaskRejected,
)
from magicians_eraser.target_tracking import TargetInitialized
from magicians_eraser.temporal import MaskResult
from magicians_eraser.vanish import (
    RevealCompleted,
    TrackingLossReason,
    TrackingLost,
    VanishCompleted,
    VanishEvent,
)


class BasicAcceptanceTests(unittest.TestCase):
    def test_all_twelve_live_trial_results_complete_the_basic_matrix(self) -> None:
        trials = tuple(
            evaluate_basic_trial(
                target=target,
                calibrated_scene=scene,
                result=_successful_result(),
                observation=_passing_observation(),
            )
            for target in BASIC_TARGETS
            for scene in ("light-detailed", "dark-minimal")
        )

        report = build_basic_acceptance_report(trials)

        self.assertEqual(report.status, "complete")
        self.assertEqual(len(report.current_trials), 12)
        self.assertEqual(report.blockers, ())
        first = report.current_trials[0]
        self.assertIsNotNone(first.metrics)
        assert first.metrics is not None
        self.assertEqual(first.metrics.capture_to_display_ms.p50, 32.0)
        self.assertEqual(first.metrics.capture_to_display_ms.p95, 47.0)
        self.assertEqual(first.metrics.tracker_inference_ms.p50, 12.0)
        self.assertEqual(first.metrics.tracker_inference_ms.p95, 18.0)
        self.assertEqual(first.metrics.acquisition_retries, 1)
        self.assertEqual(first.metrics.tracking_loss_count, 0)

    def test_visual_blocker_remains_current_until_corrected_and_rerun(self) -> None:
        failed = evaluate_basic_trial(
            target="mug",
            calibrated_scene="light-detailed",
            result=_successful_result(),
            observation=_passing_observation(recognizable_target_residue=True),
        )
        first_report = build_basic_acceptance_report((failed,))
        self.assertEqual(first_report.current_trials[0].status, "failed")
        self.assertTrue(
            any(
                "recognizable Target residue after stabilization" in blocker
                for blocker in first_report.blockers
            )
        )

        unchanged = build_basic_acceptance_report((), previous=first_report)
        self.assertEqual(unchanged.current_trials[0].status, "failed")

        corrected = evaluate_basic_trial(
            target="mug",
            calibrated_scene="light-detailed",
            result=_successful_result(),
            observation=_passing_observation(),
        )
        rerun = build_basic_acceptance_report((corrected,), previous=first_report)

        self.assertEqual(len(rerun.attempts), 2)
        self.assertEqual(rerun.current_trials[0].status, "passed")
        self.assertTrue(any("missing required trial" in blocker for blocker in rerun.blockers))

    def test_lifecycle_and_runtime_blockers_are_reported_without_retaining_images(self) -> None:
        result = _successful_result(
            omit_reveal=True,
            tracking_losses=(
                TrackingLost(
                    target_id="target-1",
                    reason=TrackingLossReason.IDENTITY_UNCERTAIN,
                    detected_at_ns=2_000_000_000,
                ),
            ),
        )
        trial = evaluate_basic_trial(
            target="ball",
            calibrated_scene="light-detailed",
            result=result,
            observation=_passing_observation(
                severe_calibrated_scene_erasure=True,
                severe_unrelated_region_erasure=True,
                normal_operation_image_persistence=True,
            ),
        )
        report = build_basic_acceptance_report((trial,))

        self.assertEqual(trial.status, "failed")
        self.assertIn("Reveal did not complete", trial.failure_reasons)
        self.assertIn("Tracking Loss occurred", trial.failure_reasons)
        self.assertIn("severe Calibrated Scene erasure", trial.failure_reasons)
        self.assertIn("severe unrelated-region erasure", trial.failure_reasons)
        self.assertIn("normal operation persisted camera imagery", trial.failure_reasons)

        with TemporaryDirectory() as directory:
            output = Path(directory) / "basic-acceptance.json"
            write_basic_acceptance_report(report, output)
            document = json.loads(output.read_text(encoding="utf-8"))
            loaded = load_basic_acceptance_report(output)

        self.assertEqual(document["schema_version"], 1)
        self.assertNotIn("frame_data", json.dumps(document))
        self.assertNotIn("video_data", json.dumps(document))
        self.assertEqual(loaded.current_trials[0].failure_reasons, trial.failure_reasons)

    def test_trial_runs_through_live_camera_session_with_selected_backend(self) -> None:
        received: list[CameraSessionConfig] = []

        trial = run_basic_trial(
            target="mug",
            calibrated_scene="light-detailed",
            observation=_passing_observation(),
            session_runner=lambda configuration: _recorded_result(received, configuration),
        )

        self.assertEqual(received, [CameraSessionConfig()])
        self.assertEqual(trial.status, "passed")


def _passing_observation(**changes: object) -> BasicTrialObservation:
    values = {
        "live_m2_webcam": True,
        "two_hand_observation": True,
        "presentation_mode": True,
        "slow_supported_movement": True,
        "reveal_at_current_target_position": True,
        "contrasting_scene_pair": ("dark-minimal", "light-detailed"),
        "recognizable_target_residue": False,
        "wrong_object_reacquisition": False,
        "severe_hand_erasure": False,
        "severe_calibrated_scene_erasure": False,
        "severe_unrelated_region_erasure": False,
        "crash_or_deadlock": False,
        "growing_delay": False,
        "silent_asset_download": False,
        "normal_operation_image_persistence": False,
        "static_fallback": False,
    }
    values.update(changes)
    return BasicTrialObservation(
        live_m2_webcam=cast(bool, values["live_m2_webcam"]),
        two_hand_observation=cast(bool, values["two_hand_observation"]),
        presentation_mode=cast(bool, values["presentation_mode"]),
        slow_supported_movement=cast(bool, values["slow_supported_movement"]),
        reveal_at_current_target_position=cast(bool, values["reveal_at_current_target_position"]),
        contrasting_scene_pair=cast(tuple[str, str], values["contrasting_scene_pair"]),
        recognizable_target_residue=cast(bool, values["recognizable_target_residue"]),
        wrong_object_reacquisition=cast(bool, values["wrong_object_reacquisition"]),
        severe_hand_erasure=cast(bool, values["severe_hand_erasure"]),
        severe_calibrated_scene_erasure=cast(bool, values["severe_calibrated_scene_erasure"]),
        severe_unrelated_region_erasure=cast(bool, values["severe_unrelated_region_erasure"]),
        crash_or_deadlock=cast(bool, values["crash_or_deadlock"]),
        growing_delay=cast(bool, values["growing_delay"]),
        silent_asset_download=cast(bool, values["silent_asset_download"]),
        normal_operation_image_persistence=cast(bool, values["normal_operation_image_persistence"]),
        static_fallback=cast(bool, values["static_fallback"]),
    )


def _successful_result(
    *,
    omit_reveal: bool = False,
    tracking_losses: tuple[TrackingLost, ...] = (),
) -> CameraSessionResult:
    timings = StageTimings(
        capture_to_display_ms=TimingSummary(p50=32.0, p95=47.0, maximum=51.0),
        temporal_inference_ms=TimingSummary(p50=12.0, p95=18.0, maximum=20.0),
        processing_ms=TimingSummary(p50=2.0, p95=3.0, maximum=4.0),
        composition_ms=TimingSummary(p50=4.0, p95=6.0, maximum=7.0),
    )
    frame = _frame()
    plate = CleanPlate(
        pixels=frame,
        measurements=CalibrationMeasurements(0.0, 100.0, 0.0),
    )
    vanish_events: list[VanishEvent] = [
        VanishCompleted(target_id="target-1", completed_at_ns=2_000_000_000)
    ]
    if not omit_reveal:
        vanish_events.append(RevealCompleted(target_id="target-1", completed_at_ns=2_250_000_000))
    vanish_events.extend(tracking_losses)
    return CameraSessionResult(
        displayed_frames=100,
        dropped_capture_frames=1,
        dropped_processing_frames=2,
        dropped_display_frames=3,
        dropped_tracking_frames=4,
        capture_interval_p50_ms=33.0,
        display_interval_p50_ms=34.0,
        processing_p50_ms=2.0,
        end_to_end_p50_ms=32.0,
        end_to_end_p95_ms=47.0,
        stage_timings=timings,
        displayed_fps=29.4,
        peak_process_memory_bytes=510_000_000,
        process_memory_growth_bytes=12_000_000,
        session_state=SessionState.READY,
        target_selection_available=True,
        clean_plate=plate,
        hand_observation=None,
        dropped_hand_frames=5,
        events=(CleanPlateCaptured(clean_plate=plate),),
        lasso_events=(LassoCompleted(candidate=cast(LassoCandidate, object())),),
        target_acquisition_events=(
            TargetMaskRejected(frame_id=1, captured_at_ns=1, reasons=()),
            TargetMaskAccepted(acquisition=cast(TargetAcquisitionInput, object())),
        ),
        target_tracking_events=(
            TargetInitialized(target_id="target-1", result=cast(MaskResult, object())),
        ),
        vanish_events=tuple(vanish_events),
    )


def _frame() -> NDArray[np.uint8]:
    return np.zeros((720, 1280, 3), dtype=np.uint8)


def _recorded_result(
    received: list[CameraSessionConfig],
    configuration: CameraSessionConfig,
) -> CameraSessionResult:
    received.append(configuration)
    return _successful_result()
