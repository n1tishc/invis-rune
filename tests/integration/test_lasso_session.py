from __future__ import annotations

import os
import threading
import unittest
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from magicians_eraser.calibration import CalibrationConfig, CleanPlateCalibration
from magicians_eraser.camera_session import (
    CameraCommand,
    CameraSession,
    CameraSessionConfig,
    DisplayDiagnostics,
    IdentityFrameProcessor,
    ProcessedFrame,
)
from magicians_eraser.camera_session_cli import OpenCVCameraSessionDisplay, render_camera_frame
from magicians_eraser.compositor import CompositorConfig
from magicians_eraser.hand_observation import (
    Handedness,
    HandIdentity,
    HandObservation,
    NormalizedLandmark,
    ObservedHand,
)
from magicians_eraser.lasso import (
    LassoCancellationReason,
    LassoCancelled,
    LassoCompleted,
    LassoConfig,
    LassoPhase,
    LassoRejected,
    LassoRejectionReason,
    LassoStarted,
)
from magicians_eraser.reveal import RevealGestureConfig
from magicians_eraser.target_acquisition import (
    MaskRejectionReason,
    TargetAcquisitionConfig,
    TargetAcquisitionInput,
    TargetAcquisitionPhase,
    TargetMaskAccepted,
    TargetMaskAcquisition,
    TargetMaskRejected,
)
from magicians_eraser.target_tracking import (
    TargetInitialized,
    TargetTracked,
    TargetTracker,
    TargetTrackingConfig,
    TargetTrackingEvent,
    TargetTrackingFailureReason,
    TargetTrackingPhase,
    TargetTrackingView,
)
from magicians_eraser.temporal import (
    FramePacket,
    MaskCandidate,
    MaskResult,
    TargetPrompt,
)
from magicians_eraser.vanish import (
    RevealCompleted,
    TrackingLossConfig,
    TrackingLossReason,
    TrackingLost,
    VanishCompleted,
    VanishConfig,
    VanishPhase,
)
from tests.lasso_support import observed_hand as _hand


class LassoCoordinatorTests(unittest.TestCase):
    def test_disabled_session_never_persists_vanish_reveal_or_tracking_loss_images(self) -> None:
        with TemporaryDirectory() as directory, _working_directory(Path(directory)):
            target_mask = np.zeros((720, 1280), dtype=np.bool_)
            target_mask[300:400, 500:620] = True

            reveal_display = _LassoDisplay(quit_after=12)
            CameraSession(
                configuration=CameraSessionConfig(
                    handoff_poll_seconds=0.001,
                    vanish=VanishConfig(
                        dissolve_duration_ms=1,
                        compositor=CompositorConfig(mask_expansion_px=0, edge_feather_px=0),
                        reveal=RevealGestureConfig(
                            post_vanish_cooldown_ms=0,
                            minimum_side_to_side_amplitude_px=200,
                            minimum_direction_delta_px=40,
                            required_direction_reversals=2,
                        ),
                        tracking_loss=TrackingLossConfig(maximum_result_age_ms=1_000_000_000_000),
                    ),
                ),
                source=_PacedSource(
                    tuple(_target_scene_frame(frame_id, target_mask) for frame_id in range(14)),
                    reveal_display,
                ),
                processor=IdentityFrameProcessor(),
                display=reveal_display,
                clock=_SteppingClock(),
                calibration=_ready_calibration(),
                hand_observer=_ScriptedHandObserver(
                    {
                        frame_id: (_open_wave_hand(x),)
                        for frame_id, x in enumerate((0.10, 0.45, 0.80, 0.45, 0.10, 0.45), start=2)
                    }
                ),
                target_tracking=_AlwaysTracking(target_mask),
            ).run()

            loss_display = _LassoDisplay(quit_after=7)
            CameraSession(
                configuration=CameraSessionConfig(
                    handoff_poll_seconds=0.001,
                    vanish=VanishConfig(
                        dissolve_duration_ms=1,
                        compositor=CompositorConfig(mask_expansion_px=0, edge_feather_px=0),
                        tracking_loss=TrackingLossConfig(occlusion_grace_ms=0),
                    ),
                ),
                source=_PacedSource(
                    tuple(_target_scene_frame(frame_id, target_mask) for frame_id in range(8)),
                    loss_display,
                ),
                processor=IdentityFrameProcessor(),
                display=loss_display,
                clock=_SteppingClock(),
                calibration=_ready_calibration(),
                hand_observer=_ScriptedHandObserver({}),
                target_tracking=_AlwaysTracking(target_mask, empty_from_frame_id=2),
            ).run()

            self.assertTrue(
                any(
                    item.vanish.phase is VanishPhase.REVEALED for item in reveal_display.diagnostics
                )
            )
            self.assertTrue(
                any(
                    item.vanish.phase is VanishPhase.TRACKING_LOST
                    for item in loss_display.diagnostics
                )
            )
            self.assertFalse(Path("local-recordings").exists())

    def test_slow_tracker_stays_bounded_and_ends_vanish_as_tracking_loss(self) -> None:
        target_mask = np.zeros((720, 1280), dtype=np.bool_)
        target_mask[300:400, 500:620] = True
        tracking = _SlowTracking(target_mask)
        display = _SlowTrackingDisplay(tracking)
        frames = tuple(_target_scene_frame(frame_id, target_mask) for frame_id in range(12))

        result = CameraSession(
            configuration=CameraSessionConfig(handoff_poll_seconds=0.001),
            source=_PacedSource(frames, display),
            processor=IdentityFrameProcessor(),
            display=display,
            clock=_SteppingClock(),
            calibration=_ready_calibration(),
            hand_observer=_ScriptedHandObserver({}),
            target_tracking=tracking,
        ).run()

        losses = [event for event in result.vanish_events if isinstance(event, TrackingLost)]
        self.assertEqual([event.reason for event in losses], [TrackingLossReason.STALE_MASK])
        self.assertGreaterEqual(tracking.dropped_frames, 2)
        self.assertGreaterEqual(len(display.diagnostics), 3)
        self.assertTrue(np.all(display.rendered_frames[-1][target_mask] == 200))

    def test_reveal_completion_clears_the_target_tracking_session_for_a_new_lasso(self) -> None:
        target_mask = np.zeros((720, 1280), dtype=np.bool_)
        target_mask[300:400, 500:620] = True
        frames = tuple(_target_scene_frame(frame_id, target_mask) for frame_id in range(14))
        tracking = _AlwaysTracking(target_mask)
        display = _LassoDisplay(quit_after=12)
        observer = _ScriptedHandObserver(
            {
                frame_id: (_open_wave_hand(x),)
                for frame_id, x in enumerate((0.10, 0.45, 0.80, 0.45, 0.10, 0.45), start=2)
            }
        )

        result = CameraSession(
            configuration=CameraSessionConfig(
                handoff_poll_seconds=0.001,
                vanish=VanishConfig(
                    dissolve_duration_ms=1,
                    compositor=CompositorConfig(mask_expansion_px=0, edge_feather_px=0),
                    reveal=RevealGestureConfig(
                        post_vanish_cooldown_ms=0,
                        minimum_side_to_side_amplitude_px=200,
                        minimum_direction_delta_px=40,
                        required_direction_reversals=2,
                    ),
                    tracking_loss=TrackingLossConfig(maximum_result_age_ms=1_000_000_000_000),
                ),
            ),
            source=_PacedSource(frames, display),
            processor=IdentityFrameProcessor(),
            display=display,
            clock=_SteppingClock(),
            calibration=_ready_calibration(),
            hand_observer=observer,
            target_tracking=tracking,
        ).run()

        self.assertTrue(any(isinstance(event, RevealCompleted) for event in result.vanish_events))
        self.assertTrue(
            any(item.vanish.phase is VanishPhase.REVEALED for item in display.diagnostics)
        )
        self.assertEqual(tracking.reset_count, 1)
        self.assertIs(tracking.view.phase, TargetTrackingPhase.IDLE)

    def test_tracking_loss_restores_raw_view_and_requires_a_fresh_lasso(self) -> None:
        target_mask = np.zeros((720, 1280), dtype=np.bool_)
        target_mask[300:400, 500:620] = True
        frames = tuple(_target_scene_frame(frame_id, target_mask) for frame_id in range(8))
        tracking = _AlwaysTracking(target_mask, empty_from_frame_id=2)
        display = _LassoDisplay(quit_after=7)

        result = CameraSession(
            configuration=CameraSessionConfig(
                handoff_poll_seconds=0.001,
                vanish=VanishConfig(
                    dissolve_duration_ms=1,
                    compositor=CompositorConfig(mask_expansion_px=0, edge_feather_px=0),
                    tracking_loss=TrackingLossConfig(occlusion_grace_ms=0),
                ),
            ),
            source=_PacedSource(frames, display),
            processor=IdentityFrameProcessor(),
            display=display,
            clock=_SteppingClock(),
            calibration=_ready_calibration(),
            hand_observer=_ScriptedHandObserver({}),
            target_tracking=tracking,
        ).run()

        lost_index = next(
            index
            for index, diagnostics in enumerate(display.diagnostics)
            if diagnostics.vanish.phase is VanishPhase.TRACKING_LOST
        )
        self.assertTrue(any(isinstance(event, TrackingLost) for event in result.vanish_events))
        self.assertEqual(
            display.diagnostics[lost_index].vanish.presentation_message,
            "Tracking lost — lasso again",
        )
        self.assertTrue(np.all(display.rendered_frames[lost_index][target_mask] == 200))
        self.assertEqual(tracking.reset_count, 1)
        self.assertIs(tracking.view.phase, TargetTrackingPhase.IDLE)
        self.assertIs(display.diagnostics[lost_index].lasso.phase, LassoPhase.IDLE)
        self.assertIs(
            display.diagnostics[lost_index + 1].vanish.phase,
            VanishPhase.TRACKING_LOST,
        )

    def test_stale_tracker_failure_ends_vanish_with_a_stale_mask_reason(self) -> None:
        target_mask = np.zeros((720, 1280), dtype=np.bool_)
        target_mask[300:400, 500:620] = True
        frames = tuple(_target_scene_frame(frame_id, target_mask) for frame_id in range(8))
        tracking = _AlwaysTracking(target_mask, reject_from_frame_id=2)
        display = _LassoDisplay(quit_after=7)

        result = CameraSession(
            configuration=CameraSessionConfig(
                handoff_poll_seconds=0.001,
                vanish=VanishConfig(
                    dissolve_duration_ms=1,
                    compositor=CompositorConfig(mask_expansion_px=0, edge_feather_px=0),
                ),
            ),
            source=_PacedSource(frames, display),
            processor=IdentityFrameProcessor(),
            display=display,
            clock=_SteppingClock(),
            calibration=_ready_calibration(),
            hand_observer=_ScriptedHandObserver({}),
            target_tracking=tracking,
        ).run()

        self.assertTrue(
            any(
                isinstance(event, TrackingLost) and event.reason.value == "stale-mask"
                for event in result.vanish_events
            )
        )
        self.assertTrue(
            any(
                diagnostics.vanish.phase is VanishPhase.TRACKING_LOST
                for diagnostics in display.diagnostics
            )
        )

    def test_pinch_cannot_start_a_lasso_before_the_session_is_ready(self) -> None:
        owner = HandIdentity(1)
        display = _LassoDisplay(quit_after=1)
        result = CameraSession(
            configuration=CameraSessionConfig(handoff_poll_seconds=0.001),
            source=_PacedSource((_frame(0),), display),
            processor=IdentityFrameProcessor(),
            display=display,
            hand_observer=_ScriptedHandObserver({0: (_hand(owner, 0.2, 0.2, pinching=True),)}),
        ).run()

        self.assertEqual(result.lasso_events, ())
        self.assertFalse(display.diagnostics[-1].lasso.sampled_points)

    def test_escape_key_maps_to_lasso_cancellation(self) -> None:
        with (
            patch("magicians_eraser.camera_session_cli.cv2.namedWindow"),
            patch("magicians_eraser.camera_session_cli.cv2.waitKey", return_value=27),
        ):
            display = OpenCVCameraSessionDisplay()
            self.assertIs(display.poll(), CameraCommand.CANCEL_LASSO)

    def test_ready_session_draws_and_completes_a_controlling_hand_lasso(self) -> None:
        frames = tuple(_frame(frame_id) for frame_id in range(4))
        owner = HandIdentity(1)
        other = HandIdentity(2)
        observer = _ScriptedHandObserver(
            {
                0: (_hand(owner, 0.2, 0.2, pinching=True),),
                1: (
                    _hand(owner, 0.8, 0.2, pinching=True),
                    _hand(other, 0.5, 0.5, pinching=True),
                ),
                2: (
                    _hand(owner, 0.8, 0.8, pinching=True),
                    _hand(other, 0.5, 0.5, pinching=False),
                ),
                3: (_hand(owner, 0.2, 0.8, pinching=False),),
            }
        )
        display = _LassoDisplay(quit_after=4)
        source = _PacedSource(frames, display)

        result = CameraSession(
            configuration=CameraSessionConfig(
                handoff_poll_seconds=0.001,
                lasso=LassoConfig(
                    sample_distance=0.05,
                    minimum_duration_ms=20.0,
                    minimum_path_length=0.5,
                    minimum_area=0.05,
                ),
            ),
            source=source,
            processor=IdentityFrameProcessor(),
            display=display,
            clock=_SteppingClock(),
            calibration=_ready_calibration(),
            hand_observer=observer,
        ).run()

        self.assertEqual(sum(isinstance(event, LassoStarted) for event in result.lasso_events), 1)
        self.assertEqual(sum(isinstance(event, LassoCompleted) for event in result.lasso_events), 1)
        completed = next(
            event for event in result.lasso_events if isinstance(event, LassoCompleted)
        )
        self.assertEqual(completed.candidate.controlling_hand, owner)
        self.assertTrue(any(item.lasso.sampled_points for item in display.diagnostics))
        self.assertTrue(any(rendered.any() for rendered in display.rendered_frames[:-1]))

    def test_delayed_monotonic_hand_observations_still_complete_a_lasso(self) -> None:
        owner = HandIdentity(1)
        display = _LassoDisplay(quit_after=5)
        result = CameraSession(
            configuration=CameraSessionConfig(
                handoff_poll_seconds=0.001,
                lasso=LassoConfig(
                    sample_distance=0.05,
                    minimum_duration_ms=20.0,
                    minimum_path_length=0.5,
                    minimum_area=0.05,
                ),
            ),
            source=_PacedSource(tuple(_frame(index) for index in range(5)), display),
            processor=IdentityFrameProcessor(),
            display=display,
            calibration=_ready_calibration(),
            hand_observer=_DelayedHandObserver(
                {
                    0: (_hand(owner, 0.2, 0.2, pinching=True),),
                    1: (_hand(owner, 0.8, 0.2, pinching=True),),
                    2: (_hand(owner, 0.8, 0.8, pinching=True),),
                    3: (_hand(owner, 0.2, 0.8, pinching=False),),
                }
            ),
        ).run()

        completed = [event for event in result.lasso_events if isinstance(event, LassoCompleted)]
        self.assertEqual(len(completed), 1)
        self.assertEqual(completed[0].candidate.completed_frame_id, 3)

    def test_invalid_lasso_reports_retry_feedback_without_a_candidate(self) -> None:
        owner = HandIdentity(1)
        display = _LassoDisplay(quit_after=4)
        result = CameraSession(
            configuration=CameraSessionConfig(
                handoff_poll_seconds=0.001,
                lasso=LassoConfig(
                    sample_distance=0.05,
                    minimum_duration_ms=500.0,
                    minimum_path_length=0.2,
                    minimum_area=0.01,
                ),
            ),
            source=_PacedSource(tuple(_frame(index) for index in range(4)), display),
            processor=IdentityFrameProcessor(),
            display=display,
            calibration=_ready_calibration(),
            hand_observer=_ScriptedHandObserver(
                {
                    0: (_hand(owner, 0.2, 0.2, pinching=True),),
                    1: (_hand(owner, 0.8, 0.2, pinching=True),),
                    2: (_hand(owner, 0.8, 0.8, pinching=True),),
                    3: (_hand(owner, 0.2, 0.8, pinching=False),),
                }
            ),
        ).run()

        rejected = [event for event in result.lasso_events if isinstance(event, LassoRejected)]
        self.assertEqual(rejected[-1].reason, LassoRejectionReason.TOO_BRIEF)
        self.assertFalse(any(isinstance(event, LassoCompleted) for event in result.lasso_events))
        self.assertIn("Retry", display.diagnostics[-1].lasso.presentation_message or "")

    def test_escape_discards_the_active_lasso(self) -> None:
        owner = HandIdentity(1)
        display = _EscapeDisplay()
        result = CameraSession(
            configuration=CameraSessionConfig(handoff_poll_seconds=0.001),
            source=_PacedSource(tuple(_frame(index) for index in range(2)), display),
            processor=IdentityFrameProcessor(),
            display=display,
            calibration=_ready_calibration(),
            hand_observer=_ScriptedHandObserver(
                {
                    0: (_hand(owner, 0.2, 0.2, pinching=True),),
                    1: (_hand(owner, 0.4, 0.2, pinching=True),),
                }
            ),
        ).run()

        cancelled = [event for event in result.lasso_events if isinstance(event, LassoCancelled)]
        self.assertEqual(cancelled[-1].reason, LassoCancellationReason.ESCAPE)
        self.assertFalse(any(isinstance(event, LassoCompleted) for event in result.lasso_events))
        self.assertEqual(display.diagnostics[-1].lasso.phase, LassoPhase.IDLE)

    def test_controlling_hand_loss_cancels_instead_of_completing(self) -> None:
        owner = HandIdentity(1)
        display = _LassoDisplay(quit_after=2)
        result = CameraSession(
            configuration=CameraSessionConfig(handoff_poll_seconds=0.001),
            source=_PacedSource(tuple(_frame(index) for index in range(2)), display),
            processor=IdentityFrameProcessor(),
            display=display,
            calibration=_ready_calibration(),
            hand_observer=_ScriptedHandObserver(
                {0: (_hand(owner, 0.2, 0.2, pinching=True),), 1: ()}
            ),
        ).run()

        cancelled = [event for event in result.lasso_events if isinstance(event, LassoCancelled)]
        self.assertEqual(
            cancelled[-1].reason,
            LassoCancellationReason.CONTROLLING_HAND_LOST,
        )
        self.assertFalse(any(isinstance(event, LassoCompleted) for event in result.lasso_events))

    def test_valid_lasso_acquires_and_visibly_previews_a_stable_target_mask(self) -> None:
        owner = HandIdentity(1)
        target_mask = np.zeros((720, 1280), dtype=np.bool_)
        target_mask[250:500, 400:800] = True
        segmenter = _StableProposalSegmenter(target_mask)
        acquisition = TargetMaskAcquisition(
            segmenter,
            TargetAcquisitionConfig(stability_frame_count=3),
        )
        display = _LassoDisplay(quit_after=7)
        result = CameraSession(
            configuration=CameraSessionConfig(
                handoff_poll_seconds=0.001,
                lasso=LassoConfig(
                    sample_distance=0.05,
                    minimum_duration_ms=20.0,
                    minimum_path_length=0.5,
                    minimum_area=0.05,
                ),
                target_acquisition=TargetAcquisitionConfig(stability_frame_count=3),
                vanish=VanishConfig(
                    tracking_loss=TrackingLossConfig(maximum_result_age_ms=1_000_000_000_000),
                ),
            ),
            source=_AcquisitionPacedSource(
                tuple(_frame(index) for index in range(7)),
                display,
                segmenter,
                acquisition,
            ),
            processor=IdentityFrameProcessor(),
            display=display,
            calibration=_ready_calibration(),
            hand_observer=_ScriptedHandObserver(
                {
                    0: (_hand(owner, 0.2, 0.2, pinching=True),),
                    1: (_hand(owner, 0.8, 0.2, pinching=True),),
                    2: (_hand(owner, 0.8, 0.8, pinching=True),),
                    3: (_hand(owner, 0.2, 0.8, pinching=False),),
                }
            ),
            target_acquisition=acquisition,
        ).run()

        accepted = [
            event
            for event in result.target_acquisition_events
            if isinstance(event, TargetMaskAccepted)
        ]
        self.assertEqual(len(accepted), 1)
        self.assertGreaterEqual(segmenter.proposal_count, 3)
        accepted_indices = [
            index
            for index, diagnostics in enumerate(display.diagnostics)
            if diagnostics.target_acquisition.phase is TargetAcquisitionPhase.ACCEPTED
        ]
        self.assertTrue(accepted_indices)
        self.assertTrue(display.rendered_frames[accepted_indices[0]].any())
        self.assertTrue(segmenter.closed)

    def test_rejected_mask_leaves_raw_view_and_allows_another_lasso(self) -> None:
        owner = HandIdentity(1)
        invalid_mask = np.zeros((720, 1280), dtype=np.bool_)
        invalid_mask[:200, :300] = True
        segmenter = _StableProposalSegmenter(invalid_mask)
        acquisition = TargetMaskAcquisition(segmenter)
        display = _LassoDisplay(quit_after=7)
        result = CameraSession(
            configuration=CameraSessionConfig(
                handoff_poll_seconds=0.001,
                lasso=LassoConfig(
                    sample_distance=0.05,
                    minimum_duration_ms=20.0,
                    minimum_path_length=0.5,
                    minimum_area=0.05,
                ),
            ),
            source=_RejectionPacedSource(
                tuple(_frame(index) for index in range(7)),
                display,
                acquisition,
            ),
            processor=IdentityFrameProcessor(),
            display=display,
            calibration=_ready_calibration(),
            hand_observer=_ScriptedHandObserver(
                {
                    0: (_hand(owner, 0.2, 0.2, pinching=True),),
                    1: (_hand(owner, 0.8, 0.2, pinching=True),),
                    2: (_hand(owner, 0.8, 0.8, pinching=True),),
                    3: (_hand(owner, 0.2, 0.8, pinching=False),),
                    5: (_hand(owner, 0.3, 0.3, pinching=True),),
                    6: (_hand(owner, 0.4, 0.3, pinching=True),),
                }
            ),
            target_acquisition=acquisition,
        ).run()

        rejected = [
            event
            for event in result.target_acquisition_events
            if isinstance(event, TargetMaskRejected)
        ]
        self.assertEqual(len(rejected), 1)
        rejected_indices = [
            index
            for index, diagnostics in enumerate(display.diagnostics)
            if diagnostics.target_acquisition.phase is TargetAcquisitionPhase.REJECTED
        ]
        self.assertTrue(rejected_indices)
        rejected_index = rejected_indices[0]
        self.assertFalse(display.rendered_frames[rejected_index].any())
        self.assertEqual(
            display.diagnostics[rejected_index].target_acquisition.presentation_message,
            "Try the lasso again",
        )
        self.assertEqual(
            sum(isinstance(event, LassoStarted) for event in result.lasso_events),
            2,
        )

    def test_accepted_lasso_initializes_and_tracks_one_target_identity(self) -> None:
        owner = HandIdentity(1)
        initial_mask = np.zeros((720, 1280), dtype=np.bool_)
        initial_mask[250:500, 400:800] = True
        moved_mask = np.zeros((720, 1280), dtype=np.bool_)
        moved_mask[250:500, 500:900] = True
        segmenter = _TrackingProposalSegmenter(initial_mask, moved_mask)
        acquisition = TargetMaskAcquisition(
            segmenter,
            TargetAcquisitionConfig(stability_frame_count=3),
        )
        tracking = TargetTracker(segmenter, close_segmenter=False)
        display = _LassoDisplay(quit_after=9)
        result = CameraSession(
            configuration=CameraSessionConfig(
                handoff_poll_seconds=0.001,
                lasso=LassoConfig(
                    sample_distance=0.05,
                    minimum_duration_ms=20.0,
                    minimum_path_length=0.5,
                    minimum_area=0.05,
                ),
                target_acquisition=TargetAcquisitionConfig(stability_frame_count=3),
                vanish=VanishConfig(
                    tracking_loss=TrackingLossConfig(maximum_result_age_ms=1_000_000_000_000),
                ),
            ),
            source=_TrackingPacedSource(
                tuple(_frame(index) for index in range(9)),
                display,
                segmenter,
                acquisition,
                tracking,
            ),
            processor=IdentityFrameProcessor(),
            display=display,
            calibration=_ready_calibration(),
            hand_observer=_ScriptedHandObserver(
                {
                    0: (_hand(owner, 0.2, 0.2, pinching=True),),
                    1: (_hand(owner, 0.8, 0.2, pinching=True),),
                    2: (_hand(owner, 0.8, 0.8, pinching=True),),
                    3: (_hand(owner, 0.2, 0.8, pinching=False),),
                    6: (_hand(owner, 0.2, 0.2, pinching=True),),
                    7: (_hand(owner, 0.8, 0.2, pinching=True),),
                }
            ),
            target_acquisition=acquisition,
            target_tracking=tracking,
        ).run()

        initialized = [
            event for event in result.target_tracking_events if isinstance(event, TargetInitialized)
        ]
        tracked = [
            event for event in result.target_tracking_events if isinstance(event, TargetTracked)
        ]
        self.assertEqual([event.target_id for event in initialized], ["target-1"])
        self.assertTrue(tracked)
        self.assertTrue(all(event.target_id == "target-1" for event in tracked))
        self.assertEqual(tracking.view.phase, TargetTrackingPhase.TRACKING)
        self.assertEqual(sum(isinstance(event, LassoStarted) for event in result.lasso_events), 1)

    def test_async_tracking_result_is_presented_with_its_own_source_frame(self) -> None:
        owner = HandIdentity(1)
        target_mask = np.zeros((720, 1280), dtype=np.bool_)
        target_mask[250:500, 400:800] = True
        segmenter = _TrackingProposalSegmenter(target_mask, target_mask)
        acquisition = TargetMaskAcquisition(
            segmenter,
            TargetAcquisitionConfig(stability_frame_count=3),
        )
        tracking = TargetTracker(segmenter, close_segmenter=False)
        display = _TrackingResultDisplay()
        result = CameraSession(
            configuration=CameraSessionConfig(
                handoff_poll_seconds=0.001,
                lasso=LassoConfig(
                    sample_distance=0.05,
                    minimum_duration_ms=20.0,
                    minimum_path_length=0.5,
                    minimum_area=0.05,
                ),
                target_acquisition=TargetAcquisitionConfig(stability_frame_count=3),
            ),
            source=_AcquisitionPacedSource(
                tuple(_frame(index) for index in range(7)),
                display,
                segmenter,
                acquisition,
            ),
            processor=IdentityFrameProcessor(),
            display=display,
            calibration=_ready_calibration(),
            hand_observer=_ScriptedHandObserver(
                {
                    0: (_hand(owner, 0.2, 0.2, pinching=True),),
                    1: (_hand(owner, 0.8, 0.2, pinching=True),),
                    2: (_hand(owner, 0.8, 0.8, pinching=True),),
                    3: (_hand(owner, 0.2, 0.8, pinching=False),),
                }
            ),
            target_acquisition=acquisition,
            target_tracking=tracking,
        ).run()

        initialized = [
            event for event in result.target_tracking_events if isinstance(event, TargetInitialized)
        ]
        self.assertEqual(len(initialized), 1)
        result_frame_id = initialized[0].result.frame_id
        self.assertTrue(
            any(
                diagnostics.target_tracking.result is not None
                and diagnostics.target_tracking.result.frame_id == frame_id == result_frame_id
                for diagnostics, frame_id in zip(
                    display.diagnostics, display.frame_ids, strict=True
                )
            )
        )

    def test_replay_composites_the_current_moving_target_after_dissolve(self) -> None:
        owner = HandIdentity(1)
        initial_mask = np.zeros((720, 1280), dtype=np.bool_)
        initial_mask[250:500, 400:800] = True
        moved_mask = np.zeros((720, 1280), dtype=np.bool_)
        moved_mask[250:500, 650:1050] = True
        frames = tuple(
            _target_scene_frame(frame_id, initial_mask if frame_id < 6 else moved_mask)
            for frame_id in range(9)
        )
        segmenter = _TrackingProposalSegmenter(initial_mask, moved_mask)
        acquisition = TargetMaskAcquisition(
            segmenter,
            TargetAcquisitionConfig(stability_frame_count=3),
        )
        tracking = TargetTracker(segmenter, close_segmenter=False)
        display = _LassoDisplay(quit_after=9)
        result = CameraSession(
            configuration=CameraSessionConfig(
                handoff_poll_seconds=0.001,
                lasso=LassoConfig(
                    sample_distance=0.05,
                    minimum_duration_ms=20.0,
                    minimum_path_length=0.5,
                    minimum_area=0.05,
                ),
                target_acquisition=TargetAcquisitionConfig(stability_frame_count=3),
                vanish=VanishConfig(
                    dissolve_duration_ms=250,
                    compositor=CompositorConfig(mask_expansion_px=0, edge_feather_px=0),
                    tracking_loss=TrackingLossConfig(maximum_result_age_ms=1_000_000_000_000),
                ),
            ),
            source=_TrackingPacedSource(frames, display, segmenter, acquisition, tracking),
            processor=IdentityFrameProcessor(),
            display=display,
            clock=_SteppingClock(),
            calibration=_ready_calibration(),
            hand_observer=_ScriptedHandObserver(
                {
                    0: (_hand(owner, 0.2, 0.2, pinching=True),),
                    1: (_hand(owner, 0.8, 0.2, pinching=True),),
                    2: (_hand(owner, 0.8, 0.8, pinching=True),),
                    3: (_hand(owner, 0.2, 0.8, pinching=False),),
                }
            ),
            target_acquisition=acquisition,
            target_tracking=tracking,
        ).run()

        vanished_index = next(
            index
            for index, diagnostics in enumerate(display.diagnostics)
            if diagnostics.vanish.phase is VanishPhase.VANISHED and display.frame_ids[index] >= 6
        )
        rendered = display.rendered_frames[vanished_index]
        self.assertTrue(np.all(rendered[moved_mask] == 0))
        self.assertTrue(np.all(rendered[initial_mask & ~moved_mask] == 30))
        self.assertTrue(any(isinstance(event, VanishCompleted) for event in result.vanish_events))

    def test_acquisition_uses_the_hand_observation_for_its_exact_proposal_frame(self) -> None:
        owner = HandIdentity(1)
        target_mask = np.zeros((720, 1280), dtype=np.bool_)
        target_mask[350:370, 630:650] = True
        acquisition_config = TargetAcquisitionConfig(
            stability_frame_count=3,
            minimum_relative_area=0.0001,
        )
        segmenter = _StableProposalSegmenter(target_mask)
        acquisition = TargetMaskAcquisition(
            segmenter,
            acquisition_config,
        )
        display = _LassoDisplay(quit_after=9)
        observer = _DelayedFrameBoundHandObserver(
            {
                0: (_hand(owner, 0.2, 0.2, pinching=True),),
                1: (_hand(owner, 0.8, 0.2, pinching=True),),
                2: (_hand(owner, 0.8, 0.8, pinching=True),),
                3: (_hand(owner, 0.2, 0.8, pinching=False),),
                4: (_hand(owner, 0.2, 0.8, pinching=False),),
                5: (_hand(owner, 0.5, 0.5, pinching=False),),
            },
        )
        result = CameraSession(
            configuration=CameraSessionConfig(
                handoff_poll_seconds=0.001,
                lasso=LassoConfig(
                    sample_distance=0.05,
                    minimum_duration_ms=20.0,
                    minimum_path_length=0.5,
                    minimum_area=0.05,
                ),
                target_acquisition=acquisition_config,
            ),
            source=_DelayedAcquisitionPacedSource(
                tuple(_frame(index) for index in range(9)),
                display,
                segmenter,
                acquisition,
            ),
            processor=IdentityFrameProcessor(),
            display=display,
            calibration=_ready_calibration(),
            hand_observer=observer,
            target_acquisition=acquisition,
        ).run()

        rejected = [
            event
            for event in result.target_acquisition_events
            if isinstance(event, TargetMaskRejected)
        ]
        self.assertEqual(len(rejected), 1)
        self.assertIn(MaskRejectionReason.HAND_OVERLAP, rejected[0].reasons)
        self.assertFalse(
            any(isinstance(event, TargetMaskAccepted) for event in result.target_acquisition_events)
        )


def _ready_calibration() -> CleanPlateCalibration:
    configuration = CalibrationConfig(
        burst_size=3,
        maximum_motion_score=1.0,
        minimum_sharpness_score=0.0,
        maximum_exposure_range=1.0,
    )
    calibration = CleanPlateCalibration(configuration)
    calibration.request_capture()
    for frame_id in range(3):
        calibration.observe(_frame(frame_id))
    calibration.close()
    return calibration


@contextmanager
def _working_directory(directory: Path) -> Iterator[None]:
    previous_directory = Path.cwd()
    os.chdir(directory)
    try:
        yield
    finally:
        os.chdir(previous_directory)


def _frame(frame_id: int) -> FramePacket:
    return FramePacket(
        frame_id=frame_id,
        captured_at_ns=1_000_000_000 + frame_id * 100_000_000,
        bgr=np.zeros((720, 1280, 3), dtype=np.uint8),
    )


def _target_scene_frame(
    frame_id: int,
    target_mask: np.ndarray[tuple[int, ...], np.dtype[np.bool_]],
) -> FramePacket:
    pixels = np.full((720, 1280, 3), 30, dtype=np.uint8)
    pixels[target_mask] = 200
    return FramePacket(
        frame_id=frame_id,
        captured_at_ns=1_000_000_000 + frame_id * 100_000_000,
        bgr=pixels,
    )


def _open_wave_hand(x: float) -> ObservedHand:
    landmarks = tuple(NormalizedLandmark(x, 0.10, 0.0) for _ in range(21))
    return ObservedHand(
        hand_id=HandIdentity(1),
        handedness=Handedness.LEFT,
        handedness_score=0.99,
        landmarks=landmarks,
        pinch_ratio=0.8,
        pinching=False,
        open_palm=True,
    )


class _AlwaysTracking:
    def __init__(
        self,
        mask: np.ndarray[tuple[int, ...], np.dtype[np.bool_]],
        *,
        empty_from_frame_id: int | None = None,
        reject_from_frame_id: int | None = None,
    ) -> None:
        self._mask = mask
        self._empty_from_frame_id = empty_from_frame_id
        self._reject_from_frame_id = reject_from_frame_id
        self._view = TargetTrackingView(
            phase=TargetTrackingPhase.TRACKING,
            configuration=TargetTrackingConfig(),
            target_id="target-1",
            result=None,
            result_frame=None,
            failure_reason=None,
            dropped_frames=0,
        )
        self.reset_count = 0

    @property
    def view(self) -> TargetTrackingView:
        return self._view

    @property
    def events(self) -> tuple[TargetTrackingEvent, ...]:
        return ()

    def initialize(self, acquisition: TargetAcquisitionInput) -> bool:
        del acquisition
        return False

    def submit(self, frame: FramePacket) -> bool:
        if self._view.phase is not TargetTrackingPhase.TRACKING:
            return False
        if self._reject_from_frame_id is not None and frame.frame_id >= self._reject_from_frame_id:
            self._view = TargetTrackingView(
                phase=TargetTrackingPhase.REJECTED,
                configuration=self._view.configuration,
                target_id=None,
                result=None,
                result_frame=None,
                failure_reason=TargetTrackingFailureReason.STALE_RESULT,
                dropped_frames=0,
            )
            return True
        mask = self._mask
        if self._empty_from_frame_id is not None and frame.frame_id >= self._empty_from_frame_id:
            mask = np.zeros(self._mask.shape, dtype=np.bool_)
        self._view = TargetTrackingView(
            phase=TargetTrackingPhase.TRACKING,
            configuration=self._view.configuration,
            target_id="target-1",
            result=MaskResult(
                "target-1",
                frame.frame_id,
                frame.captured_at_ns,
                mask,
                0.9,
                1.0,
            ),
            result_frame=frame,
            failure_reason=None,
            dropped_frames=0,
        )
        return True

    def reset(self) -> None:
        self.reset_count += 1
        self._view = TargetTrackingView(
            phase=TargetTrackingPhase.IDLE,
            configuration=self._view.configuration,
            target_id=None,
            result=None,
            result_frame=None,
            failure_reason=None,
            dropped_frames=0,
        )

    def raise_if_failed(self) -> None:
        pass

    def close(self) -> None:
        pass


class _SlowTracking:
    def __init__(self, mask: np.ndarray[tuple[int, ...], np.dtype[np.bool_]]) -> None:
        self._mask = mask
        self._release = threading.Event()
        self._first_frame: FramePacket | None = None
        self._worker: threading.Thread | None = None
        self._view = TargetTrackingView(
            phase=TargetTrackingPhase.TRACKING,
            configuration=TargetTrackingConfig(),
            target_id="target-1",
            result=None,
            result_frame=None,
            failure_reason=None,
            dropped_frames=0,
        )
        self.dropped_frames = 0

    @property
    def view(self) -> TargetTrackingView:
        return self._view

    @property
    def events(self) -> tuple[TargetTrackingEvent, ...]:
        return ()

    def initialize(self, acquisition: TargetAcquisitionInput) -> bool:
        del acquisition
        return False

    def submit(self, frame: FramePacket) -> bool:
        if self._first_frame is None:
            self._first_frame = frame
            self._worker = threading.Thread(target=self._publish_after_delay)
            self._worker.start()
        else:
            self.dropped_frames += 1
            self._view = TargetTrackingView(
                phase=self._view.phase,
                configuration=self._view.configuration,
                target_id=self._view.target_id,
                result=self._view.result,
                result_frame=self._view.result_frame,
                failure_reason=self._view.failure_reason,
                dropped_frames=self.dropped_frames,
            )
        return True

    def release(self) -> None:
        self._release.set()

    def reset(self) -> None:
        self._view = TargetTrackingView(
            phase=TargetTrackingPhase.IDLE,
            configuration=self._view.configuration,
            target_id=None,
            result=None,
            result_frame=None,
            failure_reason=None,
            dropped_frames=self.dropped_frames,
        )

    def raise_if_failed(self) -> None:
        pass

    def close(self) -> None:
        self.release()
        if self._worker is not None:
            self._worker.join()

    def _publish_after_delay(self) -> None:
        self._release.wait(timeout=1.0)
        frame = self._first_frame
        assert frame is not None
        self._view = TargetTrackingView(
            phase=TargetTrackingPhase.TRACKING,
            configuration=self._view.configuration,
            target_id="target-1",
            result=MaskResult(
                "target-1",
                frame.frame_id,
                frame.captured_at_ns,
                self._mask,
                0.9,
                200.0,
            ),
            result_frame=frame,
            failure_reason=None,
            dropped_frames=self.dropped_frames,
        )


class _SteppingClock:
    def __init__(self) -> None:
        self._now = 1_000_000_000

    def __call__(self) -> int:
        self._now += 125_000_000
        return self._now


class _ScriptedHandObserver:
    def __init__(self, hands_by_frame: dict[int, tuple[ObservedHand, ...]]) -> None:
        self._hands_by_frame = hands_by_frame
        self.latest: HandObservation | None = None

    def submit(self, frame: FramePacket) -> None:
        self.latest = HandObservation(
            source_frame_id=frame.frame_id,
            source_captured_at_ns=frame.captured_at_ns,
            observed_at_ns=frame.captured_at_ns + 1_000_000,
            hands=self._hands_by_frame.get(frame.frame_id, ()),
        )

    def observation_for(self, frame_id: int) -> HandObservation | None:
        if self.latest is not None and self.latest.source_frame_id == frame_id:
            return self.latest
        return None

    @property
    def dropped_frames(self) -> int:
        return 0

    def raise_if_failed(self) -> None:
        pass

    def close(self) -> None:
        pass


class _DelayedHandObserver(_ScriptedHandObserver):
    def __init__(self, hands_by_frame: dict[int, tuple[ObservedHand, ...]]) -> None:
        super().__init__(hands_by_frame)
        self._submitted: list[FramePacket] = []

    def submit(self, frame: FramePacket) -> None:
        self._submitted.append(frame)
        if len(self._submitted) < 2:
            return
        delayed = self._submitted[-2]
        self.latest = HandObservation(
            source_frame_id=delayed.frame_id,
            source_captured_at_ns=delayed.captured_at_ns,
            observed_at_ns=frame.captured_at_ns,
            hands=self._hands_by_frame.get(delayed.frame_id, ()),
        )

    def observation_for(self, frame_id: int) -> HandObservation | None:
        del frame_id
        return None


class _DelayedFrameBoundHandObserver(_ScriptedHandObserver):
    def __init__(self, hands_by_frame: dict[int, tuple[ObservedHand, ...]]) -> None:
        super().__init__(hands_by_frame)
        self._submitted: list[FramePacket] = []

    def submit(self, frame: FramePacket) -> None:
        self._submitted.append(frame)
        if len(self._submitted) < 2:
            return
        delayed = self._submitted[-2]
        self.latest = HandObservation(
            source_frame_id=delayed.frame_id,
            source_captured_at_ns=delayed.captured_at_ns,
            observed_at_ns=frame.captured_at_ns + 1_000_000,
            hands=self._hands_by_frame.get(delayed.frame_id, ()),
        )

    def observation_for(self, frame_id: int) -> HandObservation | None:
        if self.latest is not None and self.latest.source_frame_id == frame_id:
            return self.latest
        return None


class _PacedSource:
    capture_resolution = (1280, 720)
    canonical_resolution = (1280, 720)
    dropped_capture_frames = 0

    def __init__(self, frames: Sequence[FramePacket], display: _LassoDisplay) -> None:
        self._frames = iter(frames)
        self._display = display
        self._submitted = 0

    def read(self, timeout_seconds: float | None = None) -> FramePacket | None:
        del timeout_seconds
        if self._submitted > len(self._display.diagnostics):
            return None
        frame = next(self._frames, None)
        if frame is not None:
            self._submitted += 1
        return frame

    def close(self) -> None:
        pass


class _LassoDisplay:
    def __init__(self, *, quit_after: int) -> None:
        self._quit_after = quit_after
        self.diagnostics: list[DisplayDiagnostics] = []
        self.rendered_frames: list[np.ndarray[tuple[int, ...], np.dtype[np.uint8]]] = []
        self.frame_ids: list[int] = []

    def show(
        self,
        frame: ProcessedFrame,
        diagnostics: DisplayDiagnostics,
        *,
        debug: bool,
    ) -> None:
        self.diagnostics.append(diagnostics)
        self.rendered_frames.append(render_camera_frame(frame, diagnostics, debug=debug))
        self.frame_ids.append(frame.frame.frame_id)

    def poll(self) -> CameraCommand:
        if len(self.diagnostics) >= self._quit_after:
            return CameraCommand.QUIT
        return CameraCommand.CONTINUE

    def close(self) -> None:
        pass


class _SlowTrackingDisplay(_LassoDisplay):
    def __init__(self, tracking: _SlowTracking) -> None:
        super().__init__(quit_after=1_000_000)
        self._tracking = tracking
        self._poll_count = 0

    def poll(self) -> CameraCommand:
        self._poll_count += 1
        if self._poll_count == 4:
            self._tracking.release()
        if any(item.vanish.phase is VanishPhase.TRACKING_LOST for item in self.diagnostics):
            return CameraCommand.QUIT
        return CameraCommand.CONTINUE


class _AcquisitionPacedSource(_PacedSource):
    def __init__(
        self,
        frames: Sequence[FramePacket],
        display: _LassoDisplay,
        segmenter: _StableProposalSegmenter,
        acquisition: TargetMaskAcquisition,
    ) -> None:
        super().__init__(frames, display)
        self._segmenter = segmenter
        self._acquisition = acquisition

    def read(self, timeout_seconds: float | None = None) -> FramePacket | None:
        if (
            self._submitted >= 4
            and self._acquisition.view.phase is TargetAcquisitionPhase.EVALUATING
            and self._segmenter.proposal_count < self._submitted - 3
        ):
            return None
        if (
            self._submitted >= 6
            and self._acquisition.view.phase is TargetAcquisitionPhase.EVALUATING
        ):
            return None
        return super().read(timeout_seconds)


class _RejectionPacedSource(_PacedSource):
    def __init__(
        self,
        frames: Sequence[FramePacket],
        display: _LassoDisplay,
        acquisition: TargetMaskAcquisition,
    ) -> None:
        super().__init__(frames, display)
        self._acquisition = acquisition

    def read(self, timeout_seconds: float | None = None) -> FramePacket | None:
        if (
            self._submitted >= 4
            and self._acquisition.view.phase is TargetAcquisitionPhase.EVALUATING
        ):
            return None
        return super().read(timeout_seconds)


class _DelayedAcquisitionPacedSource(_PacedSource):
    def __init__(
        self,
        frames: Sequence[FramePacket],
        display: _LassoDisplay,
        segmenter: _StableProposalSegmenter,
        acquisition: TargetMaskAcquisition,
    ) -> None:
        super().__init__(frames, display)
        self._segmenter = segmenter
        self._acquisition = acquisition

    def read(self, timeout_seconds: float | None = None) -> FramePacket | None:
        if (
            self._submitted >= 6
            and self._acquisition.view.phase is TargetAcquisitionPhase.EVALUATING
            and self._segmenter.proposal_count < (2 if self._submitted >= 7 else 1)
        ):
            return None
        return super().read(timeout_seconds)


class _TrackingPacedSource(_AcquisitionPacedSource):
    def __init__(
        self,
        frames: Sequence[FramePacket],
        display: _LassoDisplay,
        segmenter: _TrackingProposalSegmenter,
        acquisition: TargetMaskAcquisition,
        tracking: TargetTracker,
    ) -> None:
        super().__init__(frames, display, segmenter, acquisition)
        self._tracking_segmenter = segmenter
        self._tracking = tracking

    def read(self, timeout_seconds: float | None = None) -> FramePacket | None:
        if self._submitted >= 6 and self._tracking.view.phase is TargetTrackingPhase.INITIALIZING:
            return None
        if (
            self._submitted >= 8
            and self._tracking.view.phase is TargetTrackingPhase.TRACKING
            and self._tracking_segmenter.tracked_count < 1
        ):
            return None
        return super().read(timeout_seconds)


class _TrackingResultDisplay(_LassoDisplay):
    def __init__(self) -> None:
        super().__init__(quit_after=1_000_000)

    def poll(self) -> CameraCommand:
        if any(diagnostics.target_tracking.result is not None for diagnostics in self.diagnostics):
            return CameraCommand.QUIT
        return CameraCommand.CONTINUE


class _EscapeDisplay(_LassoDisplay):
    def __init__(self) -> None:
        super().__init__(quit_after=2)
        self._cancelled = False

    def poll(self) -> CameraCommand:
        if len(self.diagnostics) == 1 and not self._cancelled:
            self._cancelled = True
            return CameraCommand.CANCEL_LASSO
        return super().poll()


class _StableProposalSegmenter:
    def __init__(self, mask: np.ndarray[tuple[int, ...], np.dtype[np.bool_]]) -> None:
        self._mask = mask
        self.proposal_count = 0
        self.closed = False

    def propose(self, frame: FramePacket, prompt: TargetPrompt) -> list[MaskCandidate]:
        del frame, prompt
        self.proposal_count += 1
        return [MaskCandidate(self._mask, 0.9)]

    def initialize(
        self,
        frame: FramePacket,
        target_id: str,
        initial_mask: np.ndarray[tuple[int, ...], np.dtype[np.bool_]],
    ) -> MaskResult:
        raise AssertionError("Ticket 09 must not initialize temporal tracking")

    def track(self, frame: FramePacket) -> MaskResult:
        raise AssertionError("Ticket 09 must not track a Target")

    def reset(self) -> None:
        pass

    def close(self) -> None:
        self.closed = True


class _TrackingProposalSegmenter(_StableProposalSegmenter):
    def __init__(
        self,
        initial_mask: np.ndarray[tuple[int, ...], np.dtype[np.bool_]],
        moved_mask: np.ndarray[tuple[int, ...], np.dtype[np.bool_]],
    ) -> None:
        super().__init__(initial_mask)
        self._initial_mask = initial_mask
        self._moved_mask = moved_mask
        self._target_id: str | None = None
        self.tracked_count = 0

    def initialize(
        self,
        frame: FramePacket,
        target_id: str,
        initial_mask: np.ndarray[tuple[int, ...], np.dtype[np.bool_]],
    ) -> MaskResult:
        np.testing.assert_array_equal(initial_mask, self._initial_mask)
        self._target_id = target_id
        return MaskResult(
            target_id,
            frame.frame_id,
            frame.captured_at_ns,
            self._initial_mask,
            0.9,
            4.0,
        )

    def track(self, frame: FramePacket) -> MaskResult:
        assert self._target_id is not None
        self.tracked_count += 1
        return MaskResult(
            self._target_id,
            frame.frame_id,
            frame.captured_at_ns,
            self._moved_mask,
            0.8,
            3.0,
        )

    def reset(self) -> None:
        self._target_id = None


if __name__ == "__main__":
    unittest.main()
