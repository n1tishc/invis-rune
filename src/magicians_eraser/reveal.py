from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import cv2
import numpy as np
from numpy.typing import NDArray

from magicians_eraser.hand_observation import HandIdentity, HandObservation, ObservedHand
from magicians_eraser.hand_protection import conservative_hand_protection
from magicians_eraser.temporal import TargetId


@dataclass(frozen=True)
class RevealGestureConfig:
    reveal_duration_ms: float = 250.0
    post_vanish_cooldown_ms: float = 500.0
    minimum_side_to_side_amplitude_px: float = 160.0
    minimum_direction_delta_px: float = 32.0
    required_direction_reversals: int = 2
    gesture_history_ms: float = 750.0
    minimum_target_separation_px: int = 24

    def __post_init__(self) -> None:
        if self.reveal_duration_ms <= 0:
            raise ValueError("Reveal transition duration must be positive")
        if self.post_vanish_cooldown_ms < 0:
            raise ValueError("Reveal cooldown must not be negative")
        if self.minimum_side_to_side_amplitude_px <= 0:
            raise ValueError("Reveal amplitude must be positive")
        if self.minimum_direction_delta_px <= 0:
            raise ValueError("Reveal direction delta must be positive")
        if self.required_direction_reversals < 1:
            raise ValueError("Reveal direction reversals must be positive")
        if self.gesture_history_ms <= 0:
            raise ValueError("Reveal gesture history must be positive")
        if self.minimum_target_separation_px < 0:
            raise ValueError("Reveal Target separation must not be negative")


@dataclass(frozen=True)
class RevealGestureEvidence:
    hand_id: HandIdentity
    open_palm: bool
    separated_from_target: bool
    side_to_side_amplitude_px: float
    direction_reversals: int
    cooldown_remaining_ms: float

    @property
    def eligible(self) -> bool:
        return self.open_palm and self.separated_from_target and self.cooldown_remaining_ms == 0.0


@dataclass(frozen=True)
class RevealGestureRequest:
    target_id: TargetId
    requested_at_ns: int
    hand_id: HandIdentity


@dataclass
class _Motion:
    samples: list[tuple[int, float]]
    last_direction: int | None = None
    direction_reversals: int = 0


class RevealGestureRecognizer:
    """Recognizes a deliberate open-palm wave away from the sole vanished Target."""

    def __init__(self, configuration: RevealGestureConfig = RevealGestureConfig()) -> None:
        self._configuration = configuration
        self._motions: dict[HandIdentity, _Motion] = {}
        self._evidence: tuple[RevealGestureEvidence, ...] = ()

    @property
    def evidence(self) -> tuple[RevealGestureEvidence, ...]:
        return self._evidence

    def cooldown_remaining_ms(self, *, vanished_at_ns: int, observed_at_ns: int) -> float:
        return max(
            0.0,
            (
                vanished_at_ns
                + _milliseconds_to_ns(self._configuration.post_vanish_cooldown_ms)
                - observed_at_ns
            )
            / 1_000_000,
        )

    def observe(
        self,
        observation: HandObservation | None,
        *,
        target_id: TargetId,
        target_mask: NDArray[np.bool_],
        vanished_at_ns: int,
        observed_at_ns: int,
    ) -> RevealGestureRequest | None:
        cooldown_remaining_ms = self.cooldown_remaining_ms(
            vanished_at_ns=vanished_at_ns,
            observed_at_ns=observed_at_ns,
        )
        if observation is None:
            self.reset()
            return None

        observed_hand_ids = {hand.hand_id for hand in observation.hands}
        self._motions = {
            hand_id: motion
            for hand_id, motion in self._motions.items()
            if hand_id in observed_hand_ids
        }

        evidence: list[RevealGestureEvidence] = []
        for hand in observation.hands:
            separated = _is_separated_from_target(
                hand,
                observation,
                target_mask,
                self._configuration.minimum_target_separation_px,
            )
            motion = self._motions.setdefault(hand.hand_id, _Motion(samples=[]))
            can_measure = (
                hand.open_palm and not hand.pinching and separated and cooldown_remaining_ms == 0
            )
            if can_measure:
                self._append_motion(motion, hand, observation, observed_at_ns, target_mask.shape[1])
            else:
                motion.samples.clear()
                motion.last_direction = None
                motion.direction_reversals = 0
            amplitude = _motion_amplitude(motion.samples)
            item = RevealGestureEvidence(
                hand_id=hand.hand_id,
                open_palm=hand.open_palm and not hand.pinching,
                separated_from_target=separated,
                side_to_side_amplitude_px=amplitude,
                direction_reversals=motion.direction_reversals,
                cooldown_remaining_ms=cooldown_remaining_ms,
            )
            evidence.append(item)
            if (
                item.eligible
                and amplitude >= self._configuration.minimum_side_to_side_amplitude_px
                and motion.direction_reversals >= self._configuration.required_direction_reversals
            ):
                self._evidence = tuple(evidence)
                self._motions.clear()
                return RevealGestureRequest(target_id, observed_at_ns, hand.hand_id)
        self._evidence = tuple(evidence)
        return None

    def reset(self) -> None:
        self._motions.clear()
        self._evidence = ()

    def _append_motion(
        self,
        motion: _Motion,
        hand: ObservedHand,
        observation: HandObservation,
        observed_at_ns: int,
        width: int,
    ) -> None:
        x = hand.landmarks[0].x * width
        motion.samples.append((observed_at_ns, x))
        earliest_ns = observed_at_ns - _milliseconds_to_ns(self._configuration.gesture_history_ms)
        motion.samples[:] = [sample for sample in motion.samples if sample[0] >= earliest_ns]
        if len(motion.samples) < 2:
            return
        delta = motion.samples[-1][1] - motion.samples[-2][1]
        if abs(delta) < self._configuration.minimum_direction_delta_px:
            return
        direction = 1 if delta > 0 else -1
        if motion.last_direction is not None and direction != motion.last_direction:
            motion.direction_reversals += 1
        motion.last_direction = direction


def _is_separated_from_target(
    hand: ObservedHand,
    observation: HandObservation,
    target_mask: NDArray[np.bool_],
    separation_px: int,
) -> bool:
    hand_observation = HandObservation(
        source_frame_id=observation.source_frame_id,
        source_captured_at_ns=observation.source_captured_at_ns,
        observed_at_ns=observation.observed_at_ns,
        hands=(hand,),
    )
    shape = (int(target_mask.shape[0]), int(target_mask.shape[1]))
    hand_mask = conservative_hand_protection(hand_observation, shape).mask
    if separation_px == 0:
        expanded_target = target_mask
    else:
        size = separation_px * 2 + 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
        expanded_target = cv2.dilate(target_mask.astype(np.uint8), kernel).astype(bool)
    return not bool(np.any(hand_mask & expanded_target))


def _motion_amplitude(samples: Iterable[tuple[int, float]]) -> float:
    positions = [x for _timestamp, x in samples]
    return max(positions) - min(positions) if positions else 0.0


def _milliseconds_to_ns(milliseconds: float) -> int:
    return int(milliseconds * 1_000_000)
