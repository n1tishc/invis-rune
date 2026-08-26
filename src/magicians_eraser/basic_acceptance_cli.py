from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from magicians_eraser.basic_acceptance import (
    BASIC_TARGETS,
    build_basic_acceptance_report,
    evaluate_basic_trial,
    failed_basic_trial,
    load_basic_acceptance_report,
    prompt_basic_trial_observation,
    write_basic_acceptance_report,
)
from magicians_eraser.camera_session import CameraSessionConfig
from magicians_eraser.camera_session_cli import run_live_camera_session
from magicians_eraser.recording import PRIVATE_DEVELOPMENT_FIXTURE_DIRECTORY


def acceptance_main(arguments: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run one live Ticket 18 trial and merge its numerical acceptance evidence."
    )
    parser.add_argument("--target", choices=BASIC_TARGETS, required=True)
    parser.add_argument("--scene", required=True, help="contrasting Calibrated Scene label")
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
        previous = load_basic_acceptance_report(options.report) if options.report.exists() else None
    except (OSError, ValueError) as error:
        print(f"Basic acceptance trial failed: {error}", file=sys.stderr)
        return 2
    try:
        configuration = CameraSessionConfig(
            tracker_inference_resolution=options.inference_resolution,
            fixture_recording_directory=fixture_directory,
        )
        result = run_live_camera_session(configuration)
        observation = prompt_basic_trial_observation()
        trial = evaluate_basic_trial(
            target=options.target,
            calibrated_scene=options.scene,
            observation=observation,
            result=result,
            configuration=configuration,
        )
    except (OSError, RuntimeError, ValueError) as error:
        observation = prompt_basic_trial_observation()
        trial = failed_basic_trial(
            target=options.target,
            calibrated_scene=options.scene,
            observation=observation,
            reason=f"live session failed: {error}",
        )
    report = build_basic_acceptance_report((trial,), previous=previous)
    try:
        write_basic_acceptance_report(report, options.report)
    except OSError as error:
        print(f"Basic acceptance report failed: {error}", file=sys.stderr)
        return 2

    print(f"Trial: {trial.target} / {trial.calibrated_scene}: {trial.status}")
    for reason in trial.failure_reasons:
        print(f"Blocker: {reason}")
    print(f"Basic acceptance report: {options.report.resolve()}")
    print(f"Matrix status: {report.status}")
    return 0 if report.status == "complete" else 1
