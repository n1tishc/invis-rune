from __future__ import annotations

import unittest

from magicians_eraser.basic_acceptance import (
    BASIC_TARGETS,
    build_basic_acceptance_report,
    evaluate_basic_trial,
)
from magicians_eraser.stress_acceptance import (
    STRESS_CONDITIONS,
    StressTrialObservation,
    build_final_acceptance_report,
    evaluate_stress_trial,
)
from magicians_eraser.vanish import TrackingLossReason, TrackingLost
from tests.integration.test_basic_acceptance import _passing_observation, _successful_result


class StressAcceptanceTests(unittest.TestCase):
    def test_complete_basic_and_stress_matrices_require_coverage_performance_and_safe_loss(
        self,
    ) -> None:
        basic = build_basic_acceptance_report(
            tuple(
                evaluate_basic_trial(
                    target=target,
                    calibrated_scene=scene,
                    result=_successful_result(),
                    observation=_passing_observation(),
                )
                for target in BASIC_TARGETS
                for scene in ("light-detailed", "dark-minimal")
            )
        )
        stress = tuple(
            evaluate_stress_trial(
                target=target,
                calibrated_scene=scene,
                result=_successful_result(
                    tracking_losses=(
                        TrackingLost(
                            target_id="target-1",
                            reason=TrackingLossReason.FULL_FRAME_EXIT,
                            detected_at_ns=2_000_000_000,
                        ),
                    )
                    if target == "remote-control" and scene == "dark-minimal"
                    else (),
                ),
                observation=_stress_observation(
                    stress_conditions=(
                        STRESS_CONDITIONS[
                            (BASIC_TARGETS.index(target) * 2 + (scene == "dark-minimal"))
                            % len(STRESS_CONDITIONS)
                        ],
                    ),
                    maximum_complete_occlusion_seconds=0.5
                    if STRESS_CONDITIONS[
                        (BASIC_TARGETS.index(target) * 2 + (scene == "dark-minimal"))
                        % len(STRESS_CONDITIONS)
                    ]
                    == "brief-complete-occlusion"
                    else 0.0,
                    tracking_loss_safely_ended_vanish=target == "remote-control"
                    and scene == "dark-minimal",
                    performance_measurement_seconds=30.0
                    if target == "mug" and scene == "light-detailed"
                    else 0.0,
                    soak_duration_seconds=300.0
                    if target == "mug" and scene == "dark-minimal"
                    else 0.0,
                ),
            )
            for target in BASIC_TARGETS
            for scene in ("light-detailed", "dark-minimal")
        )

        report = build_final_acceptance_report(basic=basic, stress_trials=stress)

        self.assertEqual(basic.status, "complete")
        self.assertEqual(report.status, "ready")
        self.assertEqual(report.stress.status, "complete")
        self.assertEqual(len(report.stress.current_trials), 12)
        self.assertEqual(report.blockers, ())

    def test_unsafe_or_overlong_occlusion_is_a_release_blocker(self) -> None:
        trial = evaluate_stress_trial(
            target="ball",
            calibrated_scene="light-detailed",
            result=_successful_result(
                tracking_losses=(
                    TrackingLost(
                        target_id="target-1",
                        reason=TrackingLossReason.IDENTITY_UNCERTAIN,
                        detected_at_ns=2_000_000_000,
                    ),
                ),
            ),
            observation=_stress_observation(
                stress_conditions=("brief-complete-occlusion",),
                maximum_complete_occlusion_seconds=0.6,
                tracking_loss_safely_ended_vanish=False,
            ),
        )

        self.assertEqual(trial.status, "failed")
        self.assertIn(
            "Tracking Loss did not restore the safe raw view and require a new Lasso",
            trial.failure_reasons,
        )
        self.assertIn(
            "complete occlusion was not greater than 0 and no longer than 0.5 seconds",
            trial.failure_reasons,
        )


def _stress_observation(**changes: object) -> StressTrialObservation:
    values = {
        "stress_conditions": ("fast-translation",),
        "tracking_loss_safely_ended_vanish": False,
        "presentation_feedback_is_essential": True,
        "debug_mode_exposes_required_diagnostics": True,
        "maximum_complete_occlusion_seconds": 0.0,
        "performance_measurement_seconds": 0.0,
        "soak_duration_seconds": 0.0,
        "unbounded_memory": False,
        "leaked_camera_or_model_worker": False,
    }
    values.update(changes)
    return StressTrialObservation(
        basic=_passing_observation(),
        stress_conditions=values["stress_conditions"],  # type: ignore[arg-type]
        tracking_loss_safely_ended_vanish=values["tracking_loss_safely_ended_vanish"],  # type: ignore[arg-type]
        presentation_feedback_is_essential=values["presentation_feedback_is_essential"],  # type: ignore[arg-type]
        debug_mode_exposes_required_diagnostics=values["debug_mode_exposes_required_diagnostics"],  # type: ignore[arg-type]
        maximum_complete_occlusion_seconds=values["maximum_complete_occlusion_seconds"],  # type: ignore[arg-type]
        performance_measurement_seconds=values["performance_measurement_seconds"],  # type: ignore[arg-type]
        soak_duration_seconds=values["soak_duration_seconds"],  # type: ignore[arg-type]
        unbounded_memory=values["unbounded_memory"],  # type: ignore[arg-type]
        leaked_camera_or_model_worker=values["leaked_camera_or_model_worker"],  # type: ignore[arg-type]
    )
