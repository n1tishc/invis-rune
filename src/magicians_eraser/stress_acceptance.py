"""Numerical and operator-observed evidence for Ticket 19 stress acceptance."""

from __future__ import annotations

import json
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Protocol

from magicians_eraser.basic_acceptance import (
    BASIC_TARGETS,
    BasicAcceptanceReport,
    BasicTrialMetrics,
    BasicTrialObservation,
    basic_metrics_from_document,
    basic_observation_failure_reasons,
    basic_observation_from_document,
    complete_illusion_failure_reasons,
    metrics_from_session_result,
)
from magicians_eraser.camera_session import CameraSessionConfig, CameraSessionResult
from magicians_eraser.vanish import TrackingLost

STRESS_CONDITIONS = (
    "fast-translation",
    "rotation",
    "apparent-scale-change",
    "brief-complete-occlusion",
    "near-frame-boundary",
)


class _MatrixTrial(Protocol):
    @property
    def target(self) -> str: ...

    @property
    def calibrated_scene(self) -> str: ...


@dataclass(frozen=True)
class StressTrialObservation:
    """Operator-confirmed stress behavior after a completed live camera session."""

    basic: BasicTrialObservation
    stress_conditions: tuple[str, ...]
    tracking_loss_safely_ended_vanish: bool
    presentation_feedback_is_essential: bool
    debug_mode_exposes_required_diagnostics: bool
    maximum_complete_occlusion_seconds: float
    performance_measurement_seconds: float
    soak_duration_seconds: float
    unbounded_memory: bool
    leaked_camera_or_model_worker: bool

    def __post_init__(self) -> None:
        invalid_conditions = set(self.stress_conditions) - set(STRESS_CONDITIONS)
        if invalid_conditions:
            raise ValueError(f"unsupported stress conditions: {sorted(invalid_conditions)}")
        if len(set(self.stress_conditions)) != len(self.stress_conditions):
            raise ValueError("stress conditions must not be repeated within one trial")
        if (
            self.maximum_complete_occlusion_seconds < 0
            or self.performance_measurement_seconds < 0
            or self.soak_duration_seconds < 0
        ):
            raise ValueError("stress measurement durations must not be negative")


@dataclass(frozen=True)
class StressTrialResult:
    target: str
    calibrated_scene: str
    status: str
    failure_reasons: tuple[str, ...]
    metrics: BasicTrialMetrics | None
    observation: StressTrialObservation

    def __post_init__(self) -> None:
        if self.target not in BASIC_TARGETS:
            raise ValueError(f"unsupported stress Target: {self.target}")
        if not self.calibrated_scene.strip():
            raise ValueError("Calibrated Scene name must not be empty")
        if self.status not in {"passed", "failed"}:
            raise ValueError("stress trial status must be passed or failed")
        if (self.status == "passed") != (not self.failure_reasons):
            raise ValueError("stress trial status must match its failure reasons")


@dataclass(frozen=True)
class StressAcceptanceReport:
    attempts: tuple[StressTrialResult, ...]
    current_trials: tuple[StressTrialResult, ...]
    status: str
    blockers: tuple[str, ...]


@dataclass(frozen=True)
class FinalAcceptanceReport:
    basic: BasicAcceptanceReport
    stress: StressAcceptanceReport
    status: str
    blockers: tuple[str, ...]


def evaluate_stress_trial(
    *,
    target: str,
    calibrated_scene: str,
    result: CameraSessionResult,
    observation: StressTrialObservation,
    configuration: CameraSessionConfig = CameraSessionConfig(),
) -> StressTrialResult:
    """Evaluate one live stress flow while allowing only safely handled Tracking Loss."""

    failures = complete_illusion_failure_reasons(
        result,
        configuration,
        require_tracking_loss_free=False,
    ) + basic_observation_failure_reasons(observation.basic)
    if not observation.stress_conditions:
        failures.append("no stress condition was completed")
    tracking_loss_count = sum(isinstance(event, TrackingLost) for event in result.vanish_events)
    if tracking_loss_count and not observation.tracking_loss_safely_ended_vanish:
        failures.append("Tracking Loss did not restore the safe raw view and require a new Lasso")
    if not observation.presentation_feedback_is_essential:
        failures.append("Presentation Mode showed feedback outside the performance contract")
    if not observation.debug_mode_exposes_required_diagnostics:
        failures.append("Debug Mode did not expose the required operator diagnostics")
    if "brief-complete-occlusion" in observation.stress_conditions and not (
        0 < observation.maximum_complete_occlusion_seconds <= 0.5
    ):
        failures.append("complete occlusion was not greater than 0 and no longer than 0.5 seconds")
    if observation.unbounded_memory:
        failures.append("unbounded memory was observed")
    if observation.leaked_camera_or_model_worker:
        failures.append("camera or model worker leaked after the session")
    return StressTrialResult(
        target=target,
        calibrated_scene=calibrated_scene,
        status="passed" if not failures else "failed",
        failure_reasons=tuple(failures),
        metrics=metrics_from_session_result(result),
        observation=observation,
    )


def failed_stress_trial(
    *,
    target: str,
    calibrated_scene: str,
    observation: StressTrialObservation,
    reason: str,
) -> StressTrialResult:
    """Retain an interrupted stress attempt without inventing unavailable telemetry."""

    return StressTrialResult(
        target=target,
        calibrated_scene=calibrated_scene,
        status="failed",
        failure_reasons=(reason,),
        metrics=None,
        observation=observation,
    )


def build_stress_acceptance_report(
    attempts: Iterable[StressTrialResult],
    *,
    previous: StressAcceptanceReport | None = None,
) -> StressAcceptanceReport:
    """Keep all attempts while judging every stress matrix cell by its latest result."""

    all_attempts = (() if previous is None else previous.attempts) + tuple(attempts)
    current_by_combination: dict[tuple[str, str], StressTrialResult] = {}
    for attempt in all_attempts:
        current_by_combination[(attempt.target, attempt.calibrated_scene)] = attempt
    current_trials = tuple(current_by_combination[key] for key in sorted(current_by_combination))
    blockers = _stress_matrix_blockers(current_trials)
    return StressAcceptanceReport(
        attempts=all_attempts,
        current_trials=current_trials,
        status="complete" if not blockers else "blocked",
        blockers=blockers,
    )


def build_final_acceptance_report(
    *,
    basic: BasicAcceptanceReport,
    stress_trials: Iterable[StressTrialResult],
    previous_stress: StressAcceptanceReport | None = None,
) -> FinalAcceptanceReport:
    """Combine the retained Ticket 18 and Ticket 19 matrices into the v1 readiness gate."""

    stress = build_stress_acceptance_report(stress_trials, previous=previous_stress)
    blockers = list(_basic_blockers(basic))
    blockers.extend(stress.blockers)
    if _matrix_keys(basic.current_trials) != _matrix_keys(stress.current_trials):
        blockers.append(
            "stress matrix does not cover the same Target/Calibrated Scene combinations"
        )
    return FinalAcceptanceReport(
        basic=basic,
        stress=stress,
        status="ready" if not blockers else "blocked",
        blockers=tuple(blockers),
    )


def write_final_acceptance_report(report: FinalAcceptanceReport, path: Path) -> None:
    """Atomically persist only numerical and operator-attested final acceptance evidence."""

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


def load_stress_acceptance_report(path: Path) -> StressAcceptanceReport:
    """Load prior stress attempts from a final report so failed cells stay visible."""

    try:
        document = json.loads(path.read_text(encoding="utf-8"))
        if document["schema_version"] != 1:
            raise ValueError("final acceptance report schema_version must be 1")
        stress = document["stress"]
        if not isinstance(stress, dict):
            raise ValueError("final acceptance report has no stress section")
        attempts = tuple(_stress_trial_from_document(item) for item in stress["attempts"])
    except (KeyError, TypeError, OSError, json.JSONDecodeError, ValueError) as error:
        raise ValueError(f"invalid final acceptance report: {path}") from error
    return build_stress_acceptance_report(attempts)


def _stress_matrix_blockers(current_trials: tuple[StressTrialResult, ...]) -> tuple[str, ...]:
    blockers: list[str] = []
    scene_pairs = {trial.observation.basic.contrasting_scene_pair for trial in current_trials}
    if len(scene_pairs) != 1:
        blockers.append(
            "stress matrix needs one operator-confirmed contrasting Calibrated Scene pair"
        )
    else:
        scenes = next(iter(scene_pairs))
        current_keys = _matrix_keys(current_trials)
        for target in BASIC_TARGETS:
            for scene in scenes:
                if (target, scene) not in current_keys:
                    blockers.append(f"missing required stress trial: {target} / {scene}")
    blockers.extend(
        f"failed stress trial: {trial.target} / {trial.calibrated_scene}: "
        + "; ".join(trial.failure_reasons)
        for trial in current_trials
        if trial.status == "failed"
    )
    completed_without_loss = sum(
        trial.status == "passed"
        and trial.metrics is not None
        and trial.metrics.tracking_loss_count == 0
        for trial in current_trials
    )
    if completed_without_loss < 10:
        blockers.append(
            "fewer than 10 stress trials completed without Tracking Loss "
            f"({completed_without_loss}/12)"
        )
    covered_conditions = {
        condition for trial in current_trials for condition in trial.observation.stress_conditions
    }
    for condition in STRESS_CONDITIONS:
        if condition not in covered_conditions:
            blockers.append(f"stress condition was not covered: {condition}")
    if not any(_meets_performance_gate(trial) for trial in current_trials):
        blockers.append(
            "missing 30-second performance measurement meeting the 15 FPS / 150 ms p95 gate"
        )
    if not any(_meets_soak_gate(trial) for trial in current_trials):
        blockers.append("missing five-minute soak with bounded latency, memory, and worker cleanup")
    return tuple(blockers)


def _basic_blockers(report: BasicAcceptanceReport) -> tuple[str, ...]:
    if report.status == "complete":
        return ()
    return tuple(f"basic acceptance blocker: {blocker}" for blocker in report.blockers)


def _matrix_keys(trials: Iterable[_MatrixTrial]) -> set[tuple[str, str]]:
    return {(trial.target, trial.calibrated_scene) for trial in trials}


def _meets_performance_gate(trial: StressTrialResult) -> bool:
    metrics = trial.metrics
    return (
        trial.status == "passed"
        and metrics is not None
        and trial.observation.performance_measurement_seconds >= 30.0
        and metrics.displayed_fps >= 15.0
        and metrics.capture_to_display_ms.p95 <= 150.0
    )


def _meets_soak_gate(trial: StressTrialResult) -> bool:
    return (
        trial.status == "passed"
        and trial.observation.soak_duration_seconds >= 300.0
        and not trial.observation.unbounded_memory
        and not trial.observation.leaked_camera_or_model_worker
    )


def _stress_trial_from_document(document: object) -> StressTrialResult:
    if not isinstance(document, dict):
        raise ValueError("stress acceptance attempt must be an object")
    metrics_document = document["metrics"]
    observation_document = document["observation"]
    if metrics_document is not None and not isinstance(metrics_document, dict):
        raise ValueError("stress acceptance metrics are invalid")
    return StressTrialResult(
        target=str(document["target"]),
        calibrated_scene=str(document["calibrated_scene"]),
        status=str(document["status"]),
        failure_reasons=tuple(str(reason) for reason in document["failure_reasons"]),
        metrics=None if metrics_document is None else _metrics_from_document(metrics_document),
        observation=_stress_observation_from_document(observation_document),
    )


def _metrics_from_document(document: dict[object, object]) -> BasicTrialMetrics:
    return basic_metrics_from_document(document)


def _stress_observation_from_document(document: object) -> StressTrialObservation:
    if not isinstance(document, dict):
        raise ValueError("stress acceptance observation must be an object")
    expected_fields = set(StressTrialObservation.__dataclass_fields__)
    if set(document) != expected_fields:
        raise ValueError("stress acceptance observation has unexpected fields")
    basic = basic_observation_from_document(document["basic"])
    conditions = document["stress_conditions"]
    if not isinstance(conditions, list) or not all(isinstance(item, str) for item in conditions):
        raise ValueError("stress conditions must be a list of strings")
    booleans = (
        "tracking_loss_safely_ended_vanish",
        "presentation_feedback_is_essential",
        "debug_mode_exposes_required_diagnostics",
        "unbounded_memory",
        "leaked_camera_or_model_worker",
    )
    if not all(isinstance(document[name], bool) for name in booleans):
        raise ValueError("stress acceptance boolean observation is invalid")
    return StressTrialObservation(
        basic=basic,
        stress_conditions=tuple(conditions),
        tracking_loss_safely_ended_vanish=document["tracking_loss_safely_ended_vanish"],
        presentation_feedback_is_essential=document["presentation_feedback_is_essential"],
        debug_mode_exposes_required_diagnostics=document["debug_mode_exposes_required_diagnostics"],
        maximum_complete_occlusion_seconds=_number(document["maximum_complete_occlusion_seconds"]),
        performance_measurement_seconds=_number(document["performance_measurement_seconds"]),
        soak_duration_seconds=_number(document["soak_duration_seconds"]),
        unbounded_memory=document["unbounded_memory"],
        leaked_camera_or_model_worker=document["leaked_camera_or_model_worker"],
    )


def _number(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ValueError("stress duration must be numeric")
    return float(value)
