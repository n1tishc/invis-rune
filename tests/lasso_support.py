from __future__ import annotations

from magicians_eraser.hand_observation import (
    INDEX_FINGER_TIP_LANDMARK_INDEX,
    Handedness,
    HandIdentity,
    NormalizedLandmark,
    ObservedHand,
)


def observed_hand(
    hand_id: HandIdentity,
    x: float,
    y: float,
    *,
    pinching: bool,
) -> ObservedHand:
    landmarks = [NormalizedLandmark(x, y, 0.0) for _ in range(21)]
    landmarks[INDEX_FINGER_TIP_LANDMARK_INDEX] = NormalizedLandmark(x, y, 0.0)
    return ObservedHand(
        hand_id=hand_id,
        handedness=Handedness.LEFT,
        handedness_score=0.99,
        landmarks=tuple(landmarks),
        pinch_ratio=0.2 if pinching else 0.8,
        pinching=pinching,
        open_palm=False,
    )
