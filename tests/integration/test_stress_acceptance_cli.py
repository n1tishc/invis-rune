from __future__ import annotations

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from magicians_eraser.basic_acceptance import (
    BASIC_TARGETS,
    build_basic_acceptance_report,
    evaluate_basic_trial,
    write_basic_acceptance_report,
)
from magicians_eraser.camera_session import CameraSessionResult
from magicians_eraser.stress_acceptance import StressTrialObservation, load_stress_acceptance_report
from magicians_eraser.stress_acceptance_cli import stress_acceptance_main
from tests.integration.test_basic_acceptance import _passing_observation, _successful_result
from tests.integration.test_stress_acceptance import _stress_observation


class StressAcceptanceCliTests(unittest.TestCase):
    def test_live_stress_trial_merges_after_the_session_and_retains_no_images(self) -> None:
        with TemporaryDirectory() as directory:
            workspace = Path(directory)
            basic_report_path = workspace / "basic.json"
            final_report_path = workspace / "final.json"
            _write_complete_basic_report(basic_report_path)
            call_order: list[str] = []

            with patch(
                "magicians_eraser.stress_acceptance_cli.run_live_camera_session",
                side_effect=lambda _: _record_live_session(call_order),
            ) as run_live_camera_session:
                with patch(
                    "magicians_eraser.stress_acceptance_cli.prompt_stress_trial_observation",
                    side_effect=lambda: _record_post_run_observation(call_order),
                ) as prompt_stress_trial_observation:
                    status = stress_acceptance_main(
                        (
                            "--target",
                            "mug",
                            "--scene",
                            "light-detailed",
                            "--basic-report",
                            str(basic_report_path),
                            "--report",
                            str(final_report_path),
                        )
                    )

            self.assertEqual(status, 1)
            run_live_camera_session.assert_called_once()
            prompt_stress_trial_observation.assert_called_once()
            self.assertEqual(call_order, ["live-session", "post-run-observation"])
            report = load_stress_acceptance_report(final_report_path)
            self.assertEqual(report.current_trials[0].target, "mug")
            self.assertEqual(report.current_trials[0].status, "passed")
            self.assertNotIn("frame_data", final_report_path.read_text(encoding="utf-8"))
            self.assertNotIn("video_data", final_report_path.read_text(encoding="utf-8"))


def _write_complete_basic_report(path: Path) -> None:
    report = build_basic_acceptance_report(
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
    write_basic_acceptance_report(report, path)


def _record_live_session(call_order: list[str]) -> CameraSessionResult:
    call_order.append("live-session")
    return _successful_result()


def _record_post_run_observation(call_order: list[str]) -> StressTrialObservation:
    call_order.append("post-run-observation")
    return _stress_observation()
