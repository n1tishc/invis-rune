from __future__ import annotations

import json
import os
import threading
import unittest
from collections.abc import Iterator, Sequence
from contextlib import contextmanager, redirect_stderr
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import MagicMock, patch

import numpy as np

from magicians_eraser.calibration import CalibrationConfig
from magicians_eraser.camera_session import (
    CameraCommand,
    CameraSession,
    CameraSessionConfig,
    DisplayDiagnostics,
    ProcessedFrame,
    write_camera_session_report,
)
from magicians_eraser.camera_session_cli import (
    camera_main,
    fixture_recording_indicator,
    parse_camera_session_config,
    render_camera_frame,
)
from magicians_eraser.live_io import (
    CameraError,
    LatestFrameCamera,
    LatestValueSlot,
    OpenCVCamera,
)
from magicians_eraser.recording import (
    DevelopmentFixtureSource,
    RecordingError,
    _DevelopmentFixtureRecorder,
    curate_development_fixture,
)
from magicians_eraser.temporal import FramePacket


class CameraSessionTests(unittest.TestCase):
    def test_session_report_exposes_live_stage_percentiles_fps_drops_and_peak_memory(self) -> None:
        source = _ScriptedSource(tuple(_frame(index) for index in range(3)))
        result = CameraSession(
            configuration=CameraSessionConfig(handoff_poll_seconds=0.001),
            source=source,
            processor=_RecordingProcessor(),
            display=_ScriptedDisplay(),
            clock=_TickingClock(start=2_000_000_000, step=1_000_000),
            memory=_ScriptedMemory((100, 120)),
        ).run()

        with TemporaryDirectory() as directory:
            output = Path(directory) / "vanish-report.json"
            write_camera_session_report(result, output)
            report = json.loads(output.read_text(encoding="utf-8"))

        self.assertEqual(report["schema_version"], 1)
        self.assertIn("capture_to_display_ms", report["stage_timings"])
        self.assertIn("temporal_inference_ms", report["stage_timings"])
        self.assertIn("composition_ms", report["stage_timings"])
        self.assertIn("p50", report["stage_timings"]["processing_ms"])
        self.assertIn("p95", report["stage_timings"]["processing_ms"])
        self.assertGreaterEqual(report["displayed_fps"], 0.0)
        self.assertEqual(report["dropped_frames"]["processing"], 0)
        self.assertEqual(report["dropped_frames"]["tracking"], 0)
        self.assertEqual(report["memory"]["peak_process_bytes"], 120)
        self.assertEqual(report["memory"]["growth_bytes"], 20)

    def test_operational_cli_builds_the_central_typed_configuration(self) -> None:
        configuration = parse_camera_session_config(
            ("--camera", "3", "--hand-model", "/tmp/hand.task")
        )

        self.assertEqual(
            configuration,
            CameraSessionConfig(camera_id=3, hand_model_path=Path("/tmp/hand.task")),
        )

        self.assertEqual(
            parse_camera_session_config(("--report", "/tmp/vanish-report.json")).report_path,
            Path("/tmp/vanish-report.json"),
        )
        self.assertEqual(
            parse_camera_session_config(
                ("--record-fixture", "local-recordings/development-fixture")
            ).fixture_recording_directory,
            Path("local-recordings/development-fixture"),
        )

        with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
            parse_camera_session_config(("--width", "640"))
        with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
            parse_camera_session_config(("--record-fixture", "/tmp/development-fixture"))

    def test_development_fixture_recording_is_opt_in_and_captures_raw_inputs(self) -> None:
        with TemporaryDirectory() as directory:
            workspace = Path(directory)
            with _working_directory(workspace):
                fixture = Path("local-recordings/recording")
                configuration = CameraSessionConfig(
                    calibration=_permissive_calibration(),
                    fixture_recording_directory=fixture,
                    handoff_poll_seconds=0.001,
                )
                display = _CaptureThenQuitDisplay()
                recorder = _fixture_recorder(fixture)
                CameraSession(
                    configuration=configuration,
                    source=_ScriptedSource(tuple(_frame(index) for index in range(8))),
                    processor=_RecordingProcessor(),
                    display=display,
                    clock=_TickingClock(start=2_000_000_000, step=1_000_000),
                    _fixture_recorder=recorder,
                ).run()

                manifest = json.loads(
                    (fixture / "development-recording.json").read_text(encoding="utf-8")
                )
                self.assertEqual(manifest["schema_version"], 1)
                self.assertEqual(manifest["kind"], "development-camera-fixture")
                self.assertEqual(manifest["camera"]["requested_resolution"], [1280, 720])
                self.assertEqual(manifest["commands"][0]["command"], "capture-clean-plate")
                self.assertGreaterEqual(len(manifest["frames"]), 3)
                self.assertTrue(all("captured_at_ns" in entry for entry in manifest["frames"]))
                self.assertTrue((fixture / manifest["frames"][0]["file"]).is_file())
                self.assertEqual(len(manifest["clean_plates"]), 1)
                self.assertTrue((fixture / manifest["clean_plates"][0]["file"]).is_file())
                replay = DevelopmentFixtureSource.open(fixture)
                self.assertEqual(replay.frames[0].frame_id, 0)
                self.assertEqual(replay.frames[0].captured_at_ns, 1_000_000_000)
                self.assertTrue(np.array_equal(replay.frames[0].bgr, _frame(0).bgr))
                self.assertEqual(replay.commands[0].command, "capture-clean-plate")
                self.assertEqual(len(replay.clean_plates), 1)
                with patch("magicians_eraser.camera_session_cli.cv2.putText") as put_text:
                    render_camera_frame(display.presented[0], display.diagnostics[0])
                self.assertIn(
                    "RECORDING DEVELOPMENT FIXTURE",
                    [call.args[1] for call in put_text.call_args_list],
                )
                curated = workspace / "shared-fixture"
                with self.assertRaisesRegex(RecordingError, "confirm-consent"):
                    curate_development_fixture(fixture, curated, consent_confirmed=False)
                curate_development_fixture(fixture, curated, consent_confirmed=True)
                self.assertTrue((curated / "development-recording.json").is_file())

    def test_normal_session_does_not_persist_camera_imagery(self) -> None:
        with TemporaryDirectory() as directory:
            workspace = Path(directory)
            with _working_directory(workspace):
                display = _CaptureResetThenQuitDisplay()
                CameraSession(
                    configuration=CameraSessionConfig(
                        calibration=_permissive_calibration(),
                        fixture_recording_directory=Path("local-recordings/not-started"),
                        handoff_poll_seconds=0.001,
                    ),
                    source=_ScriptedSource(tuple(_frame(index) for index in range(8))),
                    processor=_RecordingProcessor(),
                    display=display,
                ).run()

            self.assertEqual(list(workspace.iterdir()), [])
            self.assertTrue(
                all(item.fixture_recording_directory is None for item in display.diagnostics)
            )

    def test_failed_recording_session_discards_its_staging_directory(self) -> None:
        with TemporaryDirectory() as directory:
            workspace = Path(directory)
            with _working_directory(workspace):
                fixture = Path("local-recordings/recording")
                with self.assertRaisesRegex(RuntimeError, "camera frame processor failed"):
                    recorder = _fixture_recorder(fixture)
                    CameraSession(
                        configuration=CameraSessionConfig(
                            fixture_recording_directory=fixture,
                            handoff_poll_seconds=0.001,
                        ),
                        source=_ScriptedSource((_frame(0),)),
                        processor=_StaleProcessor(),
                        display=_NeverQuitDisplay(),
                        _fixture_recorder=recorder,
                    ).run()

                self.assertFalse(fixture.exists())
                self.assertFalse((Path("local-recordings") / ".recording.part").exists())

    def test_startup_failure_discards_the_private_recording_staging_directory(self) -> None:
        with TemporaryDirectory() as directory:
            workspace = Path(directory)
            with _working_directory(workspace):
                configuration = CameraSessionConfig(
                    fixture_recording_directory=Path("local-recordings/recording")
                )
                source = _StartupFailureSource()
                resource = MagicMock()
                with (
                    patch(
                        "magicians_eraser.camera_session_cli.parse_camera_session_config",
                        return_value=configuration,
                    ),
                    patch("magicians_eraser.camera_session_cli.verify_runtime"),
                    patch("magicians_eraser.camera_session_cli.load_backend"),
                    patch(
                        "magicians_eraser.camera_session_cli.preflight_backend", return_value=False
                    ),
                    patch(
                        "magicians_eraser.camera_session_cli.MediaPipeHandObserver.open",
                        return_value=resource,
                    ),
                    patch(
                        "magicians_eraser.camera_session_cli.EdgeTAMLiveSegmenter.load",
                        return_value=resource,
                    ),
                    patch(
                        "magicians_eraser.camera_session_cli.TargetMaskAcquisition",
                        return_value=resource,
                    ),
                    patch(
                        "magicians_eraser.camera_session_cli.TargetTracker", return_value=resource
                    ),
                    patch("magicians_eraser.camera_session_cli.OpenCVCamera.open"),
                    patch(
                        "magicians_eraser.camera_session_cli.LatestFrameCamera", return_value=source
                    ),
                ):
                    self.assertEqual(camera_main(), 2)

                self.assertTrue(source.closed)
                self.assertFalse(Path("local-recordings/recording").exists())
                self.assertFalse(Path("local-recordings/.recording.part").exists())

    def test_enabled_recording_has_a_persistent_presentation_indicator(self) -> None:
        self.assertEqual(
            fixture_recording_indicator(Path("local-recordings/demo")),
            "RECORDING DEVELOPMENT FIXTURE",
        )
        self.assertIsNone(fixture_recording_indicator(None))

    def test_debug_toggle_does_not_change_processing_and_quit_closes_every_boundary(self) -> None:
        frames = tuple(_frame(index) for index in range(3))
        source = _ScriptedSource(frames)
        processor = _RecordingProcessor()
        display = _ScriptedDisplay()
        caller_thread = threading.get_ident()

        result = CameraSession(
            configuration=CameraSessionConfig(camera_id=2),
            source=source,
            processor=processor,
            display=display,
            clock=_TickingClock(start=2_000_000_000, step=1_000_000),
        ).run()

        self.assertGreaterEqual(len(processor.frame_ids), 2)
        self.assertEqual(
            [item.frame.frame_id for item in display.presented], processor.frame_ids[:2]
        )
        self.assertEqual(display.debug_states, [False, True])
        self.assertEqual(display.thread_ids, [caller_thread, caller_thread])
        self.assertEqual(result.displayed_frames, 2)
        self.assertTrue(source.closed)
        self.assertTrue(processor.closed)
        self.assertTrue(display.closed)

    def test_main_thread_stays_responsive_and_superseded_processing_work_is_dropped(
        self,
    ) -> None:
        release_processor = threading.Event()
        source = _ScriptedSource(tuple(_frame(index) for index in range(8)))
        processor = _BlockingProcessor(release_processor)
        display = _ReleaseThenQuitDisplay(release_processor)

        result = CameraSession(
            configuration=CameraSessionConfig(handoff_poll_seconds=0.001),
            source=source,
            processor=processor,
            display=display,
            clock=_TickingClock(start=2_000_000_000, step=1_000_000),
        ).run()

        self.assertGreaterEqual(display.poll_count_before_first_frame, 4)
        self.assertGreater(result.dropped_processing_frames, 0)
        self.assertTrue(processor.closed)
        self.assertFalse(
            any(thread.name == "camera-frame-processor" for thread in threading.enumerate())
        )

    def test_capacity_one_slot_replaces_superseded_output(self) -> None:
        slot: LatestValueSlot[int] = LatestValueSlot()

        slot.publish(10)
        slot.publish(20)

        self.assertEqual(slot.receive(), 20)
        self.assertEqual(slot.dropped_values, 1)

    def test_camera_uses_injected_monotonic_clock_for_canonical_mirrored_frames(self) -> None:
        raw = np.zeros((2, 4, 3), dtype=np.uint8)
        raw[:, :2] = (1, 2, 3)
        raw[:, 2:] = (7, 8, 9)
        capture = _ScriptedCapture((raw, raw))
        source = OpenCVCamera(
            capture,
            width=4,
            height=2,
            clock=_TickingClock(start=500, step=25),
        )

        first = source.read()
        second = source.read()

        assert first is not None and second is not None
        self.assertEqual((first.frame_id, first.captured_at_ns), (0, 500))
        self.assertEqual((second.frame_id, second.captured_at_ns), (1, 525))
        self.assertTrue(np.all(first.bgr[:, :2] == (7, 8, 9)))
        self.assertTrue(np.all(first.bgr[:, 2:] == (1, 2, 3)))

    def test_repeated_latest_camera_launch_and_close_releases_capture_threads(self) -> None:
        captures: list[_ScriptedCapture] = []

        for _ in range(3):
            raw = np.zeros((2, 4, 3), dtype=np.uint8)
            capture = _ScriptedCapture((raw,))
            captures.append(capture)
            source = LatestFrameCamera(OpenCVCamera(capture, width=4, height=2))

            self.assertIsNotNone(source.read(timeout_seconds=0.1))
            source.close()

        self.assertTrue(all(capture.released for capture in captures))
        self.assertFalse(
            any(thread.name == "latest-camera-frame" for thread in threading.enumerate())
        )

    def test_capture_worker_failure_is_reported_to_the_session_boundary(self) -> None:
        source = LatestFrameCamera(OpenCVCamera(_FailingCapture(), width=1280, height=720))

        with self.assertRaisesRegex(CameraError, "capture worker failed"):
            source.read(timeout_seconds=0.1)

        source.close()

    def test_camera_end_of_stream_is_reported_instead_of_spinning(self) -> None:
        source = LatestFrameCamera(OpenCVCamera(_ScriptedCapture(()), width=1280, height=720))

        with self.assertRaisesRegex(CameraError, "ended unexpectedly"):
            source.read(timeout_seconds=0.1)

        source.close()

    def test_quit_requests_processor_stop_before_waiting_for_worker(self) -> None:
        source = _ScriptedSource((_frame(0),))
        processor = _StopAwareBlockingProcessor()
        display = _QuitAfterFourPollsDisplay()

        CameraSession(
            configuration=CameraSessionConfig(handoff_poll_seconds=0.001),
            source=source,
            processor=processor,
            display=display,
        ).run()

        self.assertTrue(processor.stop_requested)
        self.assertTrue(processor.closed)
        self.assertFalse(
            any(thread.name == "camera-frame-processor" for thread in threading.enumerate())
        )

    def test_processor_result_from_a_different_frame_fails_and_cleans_up(self) -> None:
        source = _ScriptedSource((_frame(0),))
        processor = _StaleProcessor()
        display = _NeverQuitDisplay()
        session = CameraSession(
            configuration=CameraSessionConfig(handoff_poll_seconds=0.001),
            source=source,
            processor=processor,
            display=display,
            clock=_TickingClock(start=2_000_000_000, step=1_000_000),
        )

        with self.assertRaisesRegex(RuntimeError, "processor failed"):
            session.run()

        self.assertTrue(source.closed)
        self.assertTrue(processor.closed)
        self.assertTrue(display.closed)


def _frame(frame_id: int) -> FramePacket:
    return FramePacket(
        frame_id=frame_id,
        captured_at_ns=1_000_000_000 + frame_id * 10_000_000,
        bgr=np.full((2, 4, 3), frame_id, dtype=np.uint8),
    )


def _permissive_calibration() -> CalibrationConfig:
    return CalibrationConfig(
        burst_size=3,
        maximum_motion_score=255.0,
        minimum_sharpness_score=0.0,
        maximum_exposure_range=255.0,
    )


def _fixture_recorder(directory: Path) -> _DevelopmentFixtureRecorder:
    return _DevelopmentFixtureRecorder(
        directory,
        session_metadata={
            "camera_id": 0,
            "requested_resolution": [1280, 720],
            "capture_resolution": [1920, 1080],
            "canonical_resolution": [1280, 720],
            "tracker_inference_resolution": 1024,
        },
    )


@contextmanager
def _working_directory(directory: Path) -> Iterator[None]:
    previous_directory = Path.cwd()
    os.chdir(directory)
    try:
        yield
    finally:
        os.chdir(previous_directory)


class _ScriptedSource:
    capture_resolution = (1920, 1080)
    canonical_resolution = (1280, 720)
    dropped_capture_frames = 0

    def __init__(self, frames: Sequence[FramePacket]) -> None:
        self._frames = iter(frames)
        self.closed = False

    def read(self, timeout_seconds: float | None = None) -> FramePacket | None:
        del timeout_seconds
        return next(self._frames, None)

    def close(self) -> None:
        self.closed = True


class _StartupFailureSource:
    capture_resolution = (1920, 1080)
    canonical_resolution = (1280, 720)

    def __init__(self) -> None:
        self.closed = False

    def read(self, timeout_seconds: float | None = None) -> FramePacket | None:
        del timeout_seconds
        raise CameraError("camera disconnected during startup")

    def close(self) -> None:
        self.closed = True


class _RecordingProcessor:
    def __init__(self) -> None:
        self.frame_ids: list[int] = []
        self.closed = False

    def process(self, frame: FramePacket) -> FramePacket:
        self.frame_ids.append(frame.frame_id)
        return frame

    def request_stop(self) -> None:
        pass

    def close(self) -> None:
        self.closed = True


class _BlockingProcessor(_RecordingProcessor):
    def __init__(self, release: threading.Event) -> None:
        super().__init__()
        self._release = release

    def process(self, frame: FramePacket) -> FramePacket:
        self._release.wait(timeout=1.0)
        return super().process(frame)


class _StaleProcessor(_RecordingProcessor):
    def process(self, frame: FramePacket) -> FramePacket:
        super().process(frame)
        return _frame(frame.frame_id + 1)


class _StopAwareBlockingProcessor(_RecordingProcessor):
    def __init__(self) -> None:
        super().__init__()
        self._stop = threading.Event()
        self.stop_requested = False

    def process(self, frame: FramePacket) -> FramePacket:
        self._stop.wait(timeout=1.0)
        return super().process(frame)

    def request_stop(self) -> None:
        self.stop_requested = True
        self._stop.set()


class _ScriptedDisplay:
    def __init__(self) -> None:
        self.presented: list[ProcessedFrame] = []
        self.diagnostics: list[DisplayDiagnostics] = []
        self.debug_states: list[bool] = []
        self.thread_ids: list[int] = []
        self.closed = False
        self._toggled = False

    def show(
        self,
        frame: ProcessedFrame,
        diagnostics: DisplayDiagnostics,
        *,
        debug: bool,
    ) -> None:
        self.diagnostics.append(diagnostics)
        self.presented.append(frame)
        self.debug_states.append(debug)
        self.thread_ids.append(threading.get_ident())

    def poll(self) -> CameraCommand:
        if len(self.presented) == 1 and not self._toggled:
            self._toggled = True
            return CameraCommand.TOGGLE_DEBUG
        if len(self.presented) >= 2:
            return CameraCommand.QUIT
        return CameraCommand.CONTINUE

    def close(self) -> None:
        self.closed = True


class _ReleaseThenQuitDisplay(_ScriptedDisplay):
    def __init__(self, release: threading.Event) -> None:
        super().__init__()
        self._release = release
        self.poll_count_before_first_frame = 0

    def poll(self) -> CameraCommand:
        if not self.presented:
            self.poll_count_before_first_frame += 1
            if self.poll_count_before_first_frame == 4:
                self._release.set()
            return CameraCommand.CONTINUE
        return CameraCommand.QUIT


class _NeverQuitDisplay(_ScriptedDisplay):
    def poll(self) -> CameraCommand:
        return CameraCommand.CONTINUE


class _QuitAfterFourPollsDisplay(_ScriptedDisplay):
    def __init__(self) -> None:
        super().__init__()
        self._polls = 0

    def poll(self) -> CameraCommand:
        self._polls += 1
        return CameraCommand.QUIT if self._polls == 4 else CameraCommand.CONTINUE


class _CaptureThenQuitDisplay(_ScriptedDisplay):
    def __init__(self) -> None:
        super().__init__()
        self._capture_requested = False
        self._calibrated = False

    def show(
        self,
        frame: ProcessedFrame,
        diagnostics: DisplayDiagnostics,
        *,
        debug: bool,
    ) -> None:
        self._calibrated = self._calibrated or diagnostics.calibration.target_selection_available
        super().show(frame, diagnostics, debug=debug)

    def poll(self) -> CameraCommand:
        if not self._capture_requested:
            self._capture_requested = True
            return CameraCommand.CAPTURE_CLEAN_PLATE
        return (
            CameraCommand.QUIT
            if self._calibrated and len(self.presented) >= 4
            else CameraCommand.CONTINUE
        )


class _CaptureResetThenQuitDisplay(_CaptureThenQuitDisplay):
    def __init__(self) -> None:
        super().__init__()
        self._reset_requested = False

    def poll(self) -> CameraCommand:
        if not self._capture_requested:
            self._capture_requested = True
            return CameraCommand.CAPTURE_CLEAN_PLATE
        if self._calibrated and not self._reset_requested:
            self._reset_requested = True
            return CameraCommand.RESET_SESSION
        return CameraCommand.QUIT if self._reset_requested else CameraCommand.CONTINUE


class _ScriptedCapture:
    def __init__(self, frames: Sequence[np.ndarray[tuple[int, ...], np.dtype[np.uint8]]]) -> None:
        self._frames = iter(frames)
        self.released = False

    def read(self) -> tuple[bool, np.ndarray[tuple[int, ...], np.dtype[np.uint8]] | None]:
        frame = next(self._frames, None)
        return frame is not None, frame

    def release(self) -> None:
        self.released = True


class _FailingCapture:
    def read(self) -> tuple[bool, None]:
        raise RuntimeError("camera disconnected")

    def release(self) -> None:
        pass


class _TickingClock:
    def __init__(self, *, start: int, step: int) -> None:
        self._current = start - step
        self._step = step

    def __call__(self) -> int:
        self._current += self._step
        return self._current


class _ScriptedMemory:
    def __init__(self, samples: tuple[int, ...]) -> None:
        self._samples = iter(samples)
        self._last = samples[-1]

    def current_process_bytes(self) -> int:
        return next(self._samples, self._last)
