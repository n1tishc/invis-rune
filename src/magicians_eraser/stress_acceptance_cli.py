"""Command-line collection of one Ticket 19 live stress-acceptance attempt."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from magicians_eraser.basic_acceptance import (
    BASIC_TARGETS,
    load_basic_acceptance_report,
    prompt_basic_trial_observation,
)
from magicians_eraser.camera_session import CameraSessionConfig
from magicians_eraser.camera_session_cli import run_live_camera_session
from magicians_eraser.recording import PRIVATE_DEVELOPMENT_FIXTURE_DIRECTORY
from magicians_eraser.stress_acceptance import (
    STRESS_CONDITIONS,
    StressTrialObservation,
    build_final_acceptance_report,
    evaluate_stress_trial,
    failed_stress_trial,
    load_stress_acceptance_report,
    write_final_acceptance_report,
)


def stress_acceptance_main(arguments: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run one live Ticket 19 stress trial and update the final acceptance report."
    )
    parser.add_argument("--target", choices=BASIC_TARGETS, required=True)
    parser.add_argument("--scene", required=True, help="contrasting Calibrated Scene label")
    parser.add_argument("--basic-report", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument(
        "--inference-resolution",
        type=int,
        choices=(256, 512, 768, 1024),
        default=1024,
    )
    parser.add_argument(
        "--record-fixture",
        type=Path,
        help="explicit private development recording under local-recordings/",
    )
    options = parser.parse_args(arguments)
    fixture_directory = options.record_fixture
    if fixture_directory is not None and not fixture_directory.resolve().is_relative_to(
        PRIVATE_DEVELOPMENT_FIXTURE_DIRECTORY.resolve()
    ):
        parser.error("--record-fixture must be a new directory under local-recordings/")
    try:
        basic = load_basic_acceptance_report(options.basic_report)
        previous_stress = (
            load_stress_acceptance_report(options.report) if options.report.exists() else None
        )
    except (OSError, ValueError) as error:
        print(f"Stress acceptance trial failed: {error}", file=sys.stderr)
        return 2
    try:
        configuration = CameraSessionConfig(
            tracker_inference_resolution=options.inference_resolution,
            fixture_recording_directory=fixture_directory,
        )
        result = run_live_camera_session(configuration)
        observation = prompt_stress_trial_observation()
        trial = evaluate_stress_trial(
            target=options.target,
            calibrated_scene=options.scene,
            result=result,
            observation=observation,
            configuration=configuration,
        )
    except (OSError, RuntimeError, ValueError) as error:
        observation = prompt_stress_trial_observation()
        trial = failed_stress_trial(
            target=options.target,
            calibrated_scene=options.scene,
            observation=observation,
            reason=f"live session failed: {error}",
        )
    report = build_final_acceptance_report(
        basic=basic,
        stress_trials=(trial,),
        previous_stress=previous_stress,
    )
    try:
        write_final_acceptance_report(report, options.report)
    except OSError as error:
        print(f"Final acceptance report failed: {error}", file=sys.stderr)
        return 2
    print(f"Stress trial: {trial.status}")
    print(f"Final acceptance status: {report.status}")
    if report.blockers:
        print("Blockers:")
        for blocker in report.blockers:
            print(f"- {blocker}")
    print(f"Report: {options.report.resolve()}")
    return 0 if report.status == "ready" else 1


def prompt_stress_trial_observation() -> StressTrialObservation:
    """Collect a post-run assessment; it never starts or controls the camera session."""

    basic = prompt_basic_trial_observation()
    completed_conditions = tuple(
        condition
        for condition in STRESS_CONDITIONS
        if _prompt_boolean(f"Did this trial cover {condition.replace('-', ' ')}")
    )
    return StressTrialObservation(
        basic=basic,
        stress_conditions=completed_conditions,
        tracking_loss_safely_ended_vanish=_prompt_boolean(
            "If Tracking Loss occurred, did it restore the raw view and require a new Lasso"
        ),
        presentation_feedback_is_essential=_prompt_boolean(
            "Did Presentation Mode show only performance-essential feedback"
        ),
        debug_mode_exposes_required_diagnostics=_prompt_boolean(
            "Did Debug Mode expose the required configuration and diagnostics"
        ),
        maximum_complete_occlusion_seconds=_prompt_nonnegative_seconds(
            "Longest complete occlusion in seconds (enter 0 if this trial had none)"
        ),
        performance_measurement_seconds=_prompt_nonnegative_seconds(
            "Measured performance duration in seconds (enter 0 if not measured this run)"
        ),
        soak_duration_seconds=_prompt_nonnegative_seconds(
            "Measured soak duration in seconds (enter 0 if not measured this run)"
        ),
        unbounded_memory=_prompt_boolean("Did memory grow without bound during this run"),
        leaked_camera_or_model_worker=_prompt_boolean(
            "Did a camera or model worker remain after the session closed"
        ),
    )


def _prompt_boolean(question: str) -> bool:
    while True:
        answer = input(f"{question}? [y/n]: ").strip().lower()
        if answer in {"y", "yes"}:
            return True
        if answer in {"n", "no"}:
            return False
        print("Enter y or n.")


def _prompt_nonnegative_seconds(question: str) -> float:
    while True:
        answer = input(f"{question}: ").strip()
        try:
            value = float(answer)
        except ValueError:
            print("Enter a non-negative number.")
            continue
        if value >= 0:
            return value
        print("Enter a non-negative number.")
