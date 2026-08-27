"""Numerical and operator-observed evidence for the Ticket 18 basic trial matrix."""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass
from pathlib import Path

from magicians_eraser.calibration import CleanPlateCaptured
from magicians_eraser.camera_session import CameraSessionConfig, CameraSessionResult, TimingSummary
from magicians_eraser.lasso import LassoCompleted
from magicians_eraser.target_acquisition import TargetMaskAccepted, TargetMaskRejected
from magicians_eraser.target_tracking import TargetInitialized
from magicians_eraser.vanish import RevealCompleted, TrackingLost, VanishCompleted

BASIC_TARGETS = (
    "mug",
    "hardcover-book",
    "cereal-box",
    "opaque-bottle",
    "ball",
    "remote-control",
)


@dataclass(frozen=True)
class BasicTrialObservation:
    """Operator-confirmed facts that cannot be determined from numerical telemetry."""

    live_m2_webcam: bool
    two_hand_observation: bool
    presentation_mode: bool
    slow_supported_movement: bool
    reveal_at_current_target_position: bool
    contrasting_scene_pair: tuple[str, str]
    recognizable_target_residue: bool
    wrong_object_reacquisition: bool
    severe_hand_erasure: bool
    severe_calibrated_scene_erasure: bool
    severe_unrelated_region_erasure: bool
    crash_or_deadlock: bool
    growing_delay: bool
    silent_asset_download: bool
    normal_operation_image_persistence: bool
    static_fallback: bool


@dataclass(frozen=True)
class BasicTrialMetrics:
    capture_to_display_ms: TimingSummary
    displayed_fps: float
    tracker_inference_ms: TimingSummary
    dropped_capture_frames: int
    dropped_processing_frames: int
    dropped_display_frames: int
    dropped_tracking_frames: int
    dropped_hand_frames: int
    peak_process_memory_bytes: int
    acquisition_retries: int
    tracking_loss_count: int


@dataclass(frozen=True)
class BasicTrialResult:
    target: str
    calibrated_scene: str
    status: str
    failure_reasons: tuple[str, ...]
    metrics: BasicTrialMetrics | None
    observation: BasicTrialObservation

    def __post_init__(self) -> None:
        if self.target not in BASIC_TARGETS:
            raise ValueError(f"unsupported basic Target: {self.target}")
        if not self.calibrated_scene.strip():
            raise ValueError("Calibrated Scene name must not be empty")
        if self.status not in {"passed", "failed"}:
            raise ValueError("basic trial status must be passed or failed")
        if (self.status == "passed") != (not self.failure_reasons):
            raise ValueError("basic trial status must match its failure reasons")


@dataclass(frozen=True)
class BasicAcceptanceReport:
    attempts: tuple[BasicTrialResult, ...]
    current_trials: tuple[BasicTrialResult, ...]
    status: str
    blockers: tuple[str, ...]


def evaluate_basic_trial(
    *,
    target: str,
    calibrated_scene: str,
    result: CameraSessionResult,
    observation: BasicTrialObservation,
    configuration: CameraSessionConfig = CameraSessionConfig(),
) -> BasicTrialResult:
    """Evaluate one live camera session plus its explicit operator observations."""

    failure_reasons = complete_illusion_failure_reasons(
        result,
        configuration,
        require_tracking_loss_free=True,
    ) + basic_observation_failure_reasons(observation)
    return BasicTrialResult(
        target=target,
        calibrated_scene=calibrated_scene,
        status="passed" if not failure_reasons else "failed",
        failure_reasons=tuple(failure_reasons),
        metrics=metrics_from_session_result(result),
        observation=observation,
    )


def run_basic_trial(
    *,
    target: str,
    calibrated_scene: str,
    observation: BasicTrialObservation,
    session_runner: Callable[[CameraSessionConfig], CameraSessionResult],
    configuration: CameraSessionConfig = CameraSessionConfig(),
) -> BasicTrialResult:
    """Run one live trial through the production session boundary, then assess it."""

    return evaluate_basic_trial(
        target=target,
        calibrated_scene=calibrated_scene,
        result=session_runner(configuration),
        observation=observation,
        configuration=configuration,
    )


def failed_basic_trial(
    *,
    target: str,
    calibrated_scene: str,
    observation: BasicTrialObservation,
    reason: str,
) -> BasicTrialResult:
    """Record a live-session failure without inventing telemetry that was never produced."""

    return BasicTrialResult(
        target=target,
        calibrated_scene=calibrated_scene,
        status="failed",
        failure_reasons=(reason,),
        metrics=None,
        observation=observation,
    )


def build_basic_acceptance_report(
    attempts: Iterable[BasicTrialResult],
    *,
    previous: BasicAcceptanceReport | None = None,
) -> BasicAcceptanceReport:
    """Preserve every attempt while judging completion from each combination's latest run."""

    all_attempts = (() if previous is None else previous.attempts) + tuple(attempts)
    current_by_combination: dict[tuple[str, str], BasicTrialResult] = {}
    for attempt in all_attempts:
        current_by_combination[(attempt.target, attempt.calibrated_scene)] = attempt
    current_trials = tuple(current_by_combination[key] for key in sorted(current_by_combination))
    blockers = _matrix_blockers(current_trials)
    return BasicAcceptanceReport(
        attempts=all_attempts,
        current_trials=current_trials,
        status="complete" if not blockers else "blocked",
        blockers=blockers,
    )


def write_basic_acceptance_report(report: BasicAcceptanceReport, path: Path) -> None:
    """Persist the numerical/attestation report only; it contains no camera imagery."""

    output = path.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    document = asdict(report)
    document["schema_version"] = 1
    temporary = output.with_name(f".{output.name}.part")
    try:
        temporary.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")
        temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)


def load_basic_acceptance_report(path: Path) -> BasicAcceptanceReport:
    """Load prior attempts so an unresolved failure remains visible until rerun."""

    try:
        document = json.loads(path.read_text(encoding="utf-8"))
        if document["schema_version"] != 1:
            raise ValueError("basic acceptance report schema_version must be 1")
        attempts = tuple(_trial_from_document(item) for item in document["attempts"])
    except (KeyError, TypeError, OSError, json.JSONDecodeError, ValueError) as error:
        raise ValueError(f"invalid basic acceptance report: {path}") from error
    return build_basic_acceptance_report(attempts)


def basic_observation_from_document(document: object) -> BasicTrialObservation:
    """Decode a saved operator observation for another acceptance report."""

    if not isinstance(document, dict):
        raise ValueError("basic acceptance observation must be an object")
    return _observation_from_document(document)


def basic_metrics_from_document(document: object) -> BasicTrialMetrics:
    """Decode shared numerical evidence from a persisted acceptance report."""

    if not isinstance(document, dict):
        raise ValueError("basic acceptance metrics must be an object")
    return _metrics_from_document(document)


def prompt_basic_trial_observation() -> BasicTrialObservation:
    """Collect the operator's assessment only after its live trial has finished."""

    scene_pair = _prompt_scene_pair()
    answers = {
        "live_m2_webcam": _prompt_boolean("Did this use the live M2 webcam"),
        "two_hand_observation": _prompt_boolean("Did this use two-hand observation"),
        "presentation_mode": _prompt_boolean("Did judged behavior use Presentation Mode"),
        "slow_supported_movement": _prompt_boolean("Did slow supported movement complete"),
        "reveal_at_current_target_position": _prompt_boolean(
            "Did Reveal occur at the current Target position"
        ),
        "recognizable_target_residue": _prompt_boolean(
            "Was recognizable Target residue present after stabilization"
        ),
        "wrong_object_reacquisition": _prompt_boolean("Did wrong-object reacquisition occur"),
        "severe_hand_erasure": _prompt_boolean("Did severe hand erasure occur"),
        "severe_calibrated_scene_erasure": _prompt_boolean(
            "Did severe Calibrated Scene erasure occur"
        ),
        "severe_unrelated_region_erasure": _prompt_boolean(
            "Did severe unrelated-region erasure occur"
        ),
        "crash_or_deadlock": _prompt_boolean("Did a crash or deadlock occur"),
        "growing_delay": _prompt_boolean("Did delay grow during the trial"),
        "silent_asset_download": _prompt_boolean("Did any silent asset download occur"),
        "normal_operation_image_persistence": _prompt_boolean(
            "Did normal operation persist camera imagery"
        ),
        "static_fallback": _prompt_boolean("Did a static fallback occur"),
    }
    return BasicTrialObservation(contrasting_scene_pair=scene_pair, **answers)


def complete_illusion_failure_reasons(
    result: CameraSessionResult,
    configuration: CameraSessionConfig,
    *,
    require_tracking_loss_free: bool,
) -> list[str]:
    """Return observable lifecycle/configuration failures for one live illusion flow."""

    failures: list[str] = []
    required_events = (
        (CleanPlateCaptured, "Clean Plate capture did not complete", result.events),
        (LassoCompleted, "Lasso did not complete", result.lasso_events),
        (
            TargetMaskAccepted,
            "validated acquisition did not complete",
            result.target_acquisition_events,
        ),
        (TargetInitialized, "Target tracking did not initialize", result.target_tracking_events),
        (VanishCompleted, "Vanish did not complete", result.vanish_events),
        (RevealCompleted, "Reveal did not complete", result.vanish_events),
    )
    for event_type, message, events in required_events:
        if not any(isinstance(event, event_type) for event in events):
            failures.append(message)
    if configuration.camera_id != 0:
        failures.append("trial did not use live M2 webcam camera 0")
    if configuration.tracker_device != "mps":
        failures.append("selected temporal backend was not MPS")
    if configuration.target_tracking.backend_name != "edgetam":
        failures.append("selected temporal backend was not EdgeTAM")
    if require_tracking_loss_free and any(
        isinstance(event, TrackingLost) for event in result.vanish_events
    ):
        failures.append("Tracking Loss occurred")
    return failures


def basic_observation_failure_reasons(observation: BasicTrialObservation) -> list[str]:
    """Return operator-observed basic safety and visual failures."""

    failures: list[str] = []
    required_observations = (
        (observation.live_m2_webcam, "trial did not use the live M2 webcam"),
        (observation.two_hand_observation, "two-hand observation was not used"),
        (observation.presentation_mode, "trial did not use Presentation Mode"),
        (observation.slow_supported_movement, "slow supported movement did not complete"),
        (
            observation.reveal_at_current_target_position,
            "Reveal was not observed at the current Target position",
        ),
    )
    for passed, message in required_observations:
        if not passed:
            failures.append(message)
    release_blockers = (
        (
            observation.recognizable_target_residue,
            "recognizable Target residue after stabilization",
        ),
        (observation.wrong_object_reacquisition, "wrong-object reacquisition"),
        (observation.severe_hand_erasure, "severe hand erasure"),
        (observation.severe_calibrated_scene_erasure, "severe Calibrated Scene erasure"),
        (observation.severe_unrelated_region_erasure, "severe unrelated-region erasure"),
        (observation.crash_or_deadlock, "crash or deadlock"),
        (observation.growing_delay, "growing delay"),
        (observation.silent_asset_download, "silent asset download"),
        (
            observation.normal_operation_image_persistence,
            "normal operation persisted camera imagery",
        ),
        (observation.static_fallback, "static fallback"),
    )
    failures.extend(message for observed, message in release_blockers if observed)
    return failures


def metrics_from_session_result(result: CameraSessionResult) -> BasicTrialMetrics:
    """Extract the numerical evidence shared by basic and stress acceptance trials."""

    return BasicTrialMetrics(
        capture_to_display_ms=result.stage_timings.capture_to_display_ms,
        displayed_fps=result.displayed_fps,
        tracker_inference_ms=result.stage_timings.temporal_inference_ms,
        dropped_capture_frames=result.dropped_capture_frames,
        dropped_processing_frames=result.dropped_processing_frames,
        dropped_display_frames=result.dropped_display_frames,
        dropped_tracking_frames=result.dropped_tracking_frames,
        dropped_hand_frames=result.dropped_hand_frames,
        peak_process_memory_bytes=result.peak_process_memory_bytes,
        acquisition_retries=sum(
            isinstance(event, TargetMaskRejected) for event in result.target_acquisition_events
        ),
        tracking_loss_count=sum(isinstance(event, TrackingLost) for event in result.vanish_events),
    )


def _matrix_blockers(current_trials: tuple[BasicTrialResult, ...]) -> tuple[str, ...]:
    blockers: list[str] = []
    scene_pairs = {trial.observation.contrasting_scene_pair for trial in current_trials}
    if len(scene_pairs) != 1:
        blockers.append(
            "basic matrix needs one operator-confirmed contrasting Calibrated Scene pair"
        )
    else:
        scenes = next(iter(scene_pairs))
        for target in BASIC_TARGETS:
            for scene in scenes:
                if (target, scene) not in {
                    (trial.target, trial.calibrated_scene) for trial in current_trials
                }:
                    blockers.append(f"missing required trial: {target} / {scene}")
    blockers.extend(
        f"failed trial: {trial.target} / {trial.calibrated_scene}: "
        + "; ".join(trial.failure_reasons)
        for trial in current_trials
        if trial.status == "failed"
    )
    return tuple(blockers)


def _trial_from_document(document: object) -> BasicTrialResult:
    if not isinstance(document, dict):
        raise ValueError("basic acceptance attempt must be an object")
    metrics = document["metrics"]
    observation = document["observation"]
    if metrics is not None and not isinstance(metrics, dict) or not isinstance(observation, dict):
        raise ValueError("basic acceptance attempt has invalid metrics or observation")
    return BasicTrialResult(
        target=str(document["target"]),
        calibrated_scene=str(document["calibrated_scene"]),
        status=str(document["status"]),
        failure_reasons=tuple(str(reason) for reason in document["failure_reasons"]),
        metrics=None if metrics is None else _metrics_from_document(metrics),
        observation=_observation_from_document(observation),
    )


def _timing_from_document(document: object) -> TimingSummary:
    if not isinstance(document, dict):
        raise ValueError("timing summary must be an object")
    return TimingSummary(
        p50=float(document["p50"]),
        p95=float(document["p95"]),
        maximum=float(document["maximum"]),
    )


def _metrics_from_document(document: dict[object, object]) -> BasicTrialMetrics:
    return BasicTrialMetrics(
        capture_to_display_ms=_timing_from_document(document["capture_to_display_ms"]),
        displayed_fps=_float_from_document(document["displayed_fps"]),
        tracker_inference_ms=_timing_from_document(document["tracker_inference_ms"]),
        dropped_capture_frames=_integer_from_document(document["dropped_capture_frames"]),
        dropped_processing_frames=_integer_from_document(document["dropped_processing_frames"]),
        dropped_display_frames=_integer_from_document(document["dropped_display_frames"]),
        dropped_tracking_frames=_integer_from_document(document["dropped_tracking_frames"]),
        dropped_hand_frames=_integer_from_document(document["dropped_hand_frames"]),
        peak_process_memory_bytes=_integer_from_document(document["peak_process_memory_bytes"]),
        acquisition_retries=_integer_from_document(document["acquisition_retries"]),
        tracking_loss_count=_integer_from_document(document["tracking_loss_count"]),
    )


def _observation_from_document(document: dict[object, object]) -> BasicTrialObservation:
    expected_fields = set(BasicTrialObservation.__dataclass_fields__)
    boolean_fields = expected_fields - {"contrasting_scene_pair"}
    if set(document) != expected_fields or not all(
        isinstance(document[name], bool) for name in boolean_fields
    ):
        raise ValueError("basic acceptance observation is invalid")
    values: dict[str, bool] = {
        str(name): value for name, value in document.items() if isinstance(value, bool)
    }
    scene_pair = _scene_pair_from_document(document["contrasting_scene_pair"])
    return BasicTrialObservation(
        live_m2_webcam=values["live_m2_webcam"],
        two_hand_observation=values["two_hand_observation"],
        presentation_mode=values["presentation_mode"],
        slow_supported_movement=values["slow_supported_movement"],
        reveal_at_current_target_position=values["reveal_at_current_target_position"],
        contrasting_scene_pair=scene_pair,
        recognizable_target_residue=values["recognizable_target_residue"],
        wrong_object_reacquisition=values["wrong_object_reacquisition"],
        severe_hand_erasure=values["severe_hand_erasure"],
        severe_calibrated_scene_erasure=values["severe_calibrated_scene_erasure"],
        severe_unrelated_region_erasure=values["severe_unrelated_region_erasure"],
        crash_or_deadlock=values["crash_or_deadlock"],
        growing_delay=values["growing_delay"],
        silent_asset_download=values["silent_asset_download"],
        normal_operation_image_persistence=values["normal_operation_image_persistence"],
        static_fallback=values["static_fallback"],
    )


def _float_from_document(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ValueError("report number must be numeric")
    return float(value)


def _integer_from_document(value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError("report integer must be an integer")
    return value


def _prompt_boolean(question: str) -> bool:
    while True:
        answer = input(f"{question}? [y/n]: ").strip().lower()
        if answer in {"y", "yes"}:
            return True
        if answer in {"n", "no"}:
            return False
        print("Enter y or n.")


def _prompt_scene_pair() -> tuple[str, str]:
    while True:
        answer = input("Enter the two contrasting Calibrated Scene labels, comma-separated: ")
        try:
            return _scene_pair_from_document(answer.split(","))
        except ValueError:
            print("Enter two distinct, non-empty scene labels separated by one comma.")


def _scene_pair_from_document(value: object) -> tuple[str, str]:
    if not isinstance(value, list | tuple) or len(value) != 2:
        raise ValueError("contrasting Calibrated Scene pair must have two labels")
    scenes = tuple(str(scene).strip() for scene in value)
    if not all(scenes) or scenes[0] == scenes[1]:
        raise ValueError("contrasting Calibrated Scene pair labels must be distinct and non-empty")
    first, second = sorted(scenes)
    return first, second
