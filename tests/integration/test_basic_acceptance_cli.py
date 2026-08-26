from __future__ import annotations

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from magicians_eraser.basic_acceptance import BasicTrialObservation, load_basic_acceptance_report
from magicians_eraser.basic_acceptance_cli import acceptance_main
from magicians_eraser.camera_session import CameraSessionResult
from tests.integration.test_basic_acceptance import _passing_observation, _successful_result


class BasicAcceptanceCliTests(unittest.TestCase):
    def test_live_trial_command_merges_a_numerical_operator_assessment_without_images(self) -> None:
        with TemporaryDirectory() as directory:
            workspace = Path(directory)
            report_path = workspace / "basic-acceptance.json"
            call_order: list[str] = []

            with patch(
                "magicians_eraser.basic_acceptance_cli.run_live_camera_session",
                side_effect=lambda _: _record_live_session(call_order),
            ) as run_live_camera_session:
                with patch(
                    "magicians_eraser.basic_acceptance_cli.prompt_basic_trial_observation",
                    side_effect=lambda: _record_post_run_observation(call_order),
                ) as prompt_basic_trial_observation:
                    status = acceptance_main(
                        (
                            "--target",
                            "mug",
                            "--scene",
                            "light-detailed",
                            "--report",
                            str(report_path),
                        )
                    )

            self.assertEqual(status, 1)
            run_live_camera_session.assert_called_once()
            prompt_basic_trial_observation.assert_called_once()
            self.assertEqual(call_order, ["live-session", "post-run-observation"])
            report = load_basic_acceptance_report(report_path)
            self.assertEqual(report.current_trials[0].target, "mug")
            self.assertEqual(report.current_trials[0].status, "passed")
            self.assertNotIn("frame_data", report_path.read_text(encoding="utf-8"))

    def test_live_session_crash_is_retained_as_a_failed_combination(self) -> None:
        with TemporaryDirectory() as directory:
            workspace = Path(directory)
            report_path = workspace / "basic-acceptance.json"

            with patch(
                "magicians_eraser.basic_acceptance_cli.run_live_camera_session",
                side_effect=RuntimeError("camera worker stopped"),
            ):
                with patch(
                    "magicians_eraser.basic_acceptance_cli.prompt_basic_trial_observation",
                    return_value=_passing_observation(),
                ):
                    status = acceptance_main(
                        (
                            "--target",
                            "mug",
                            "--scene",
                            "light-detailed",
                            "--report",
                            str(report_path),
                        )
                    )

            report = load_basic_acceptance_report(report_path)
            self.assertEqual(status, 1)
            self.assertEqual(report.current_trials[0].status, "failed")
            self.assertEqual(report.current_trials[0].metrics, None)
            self.assertTrue(
                any(
                    "live session failed: camera worker stopped" in blocker
                    for blocker in report.blockers
                )
            )


def _record_live_session(call_order: list[str]) -> CameraSessionResult:
    call_order.append("live-session")
    return _successful_result()


def _record_post_run_observation(call_order: list[str]) -> BasicTrialObservation:
    call_order.append("post-run-observation")
    return _passing_observation()
