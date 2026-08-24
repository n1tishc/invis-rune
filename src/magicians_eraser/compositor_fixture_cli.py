from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
from collections.abc import Sequence
from pathlib import Path

import cv2
import numpy as np
from numpy.typing import NDArray
from PIL import Image

from magicians_eraser.compositor import CANONICAL_HEIGHT, CANONICAL_WIDTH


def fixture_main(arguments: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Create an explicit synthetic 720p Clean Plate compositor fixture."
    )
    parser.add_argument("--output", type=Path, required=True)
    options = parser.parse_args(arguments)

    output = options.output.resolve()
    try:
        if output.exists():
            raise FileExistsError(f"fixture output already exists: {output}")
        _write_fixture(output)
    except (OSError, ValueError) as error:
        print(f"Synthetic compositor fixture creation failed: {error}", file=sys.stderr)
        return 2

    print(f"Synthetic compositor fixture: {output}")
    return 0


def _write_fixture(output: Path) -> None:
    frames_directory = output / "frames"
    masks_directory = output / "masks"
    frames_directory.mkdir(parents=True)
    masks_directory.mkdir()
    try:
        clean_plate = _clean_plate()
        _write_bgr(clean_plate, output / "clean_plate.png")
        poses = (
            ("stationary", (300, 390), 0.0, 1.0),
            ("translation", (500, 390), 0.0, 1.0),
            ("rotation", (700, 380), 24.0, 1.0),
            ("scale", (930, 370), -12.0, 1.35),
        )
        entries: list[dict[str, object]] = []
        for index, (motion, center, angle, scale) in enumerate(poses):
            frame, mask = _target_frame(clean_plate, center, angle, scale)
            frame_name = f"frames/{index:06d}.png"
            mask_name = f"masks/{index:06d}.png"
            _write_bgr(frame, output / frame_name)
            Image.fromarray(mask, mode="L").save(output / mask_name)
            entries.append(
                {
                    "file": frame_name,
                    "mask": mask_name,
                    "frame_id": index,
                    "captured_at_ns": 1_000_000_000 + index * 33_333_333,
                    "motion": motion,
                }
            )
        manifest = {
            "schema_version": 1,
            "fixture_id": "synthetic-cube-stationary-translation-rotation-scale",
            "clean_plate": "clean_plate.png",
            "frames": entries,
        }
        (output / "compositing.json").write_text(
            json.dumps(manifest, indent=2) + "\n",
            encoding="utf-8",
        )
    except Exception:
        shutil.rmtree(output)
        raise


def _clean_plate() -> NDArray[np.uint8]:
    y = np.arange(CANONICAL_HEIGHT, dtype=np.uint16)[:, np.newaxis]
    x = np.arange(CANONICAL_WIDTH, dtype=np.uint16)[np.newaxis, :]
    frame = np.empty((CANONICAL_HEIGHT, CANONICAL_WIDTH, 3), dtype=np.uint8)
    frame[:, :, 0] = np.asarray(65 + (x % 90) // 3, dtype=np.uint8)
    frame[:, :, 1] = np.asarray(90 + (y % 120) // 4, dtype=np.uint8)
    frame[:, :, 2] = np.asarray(105 + ((x + y) % 100) // 5, dtype=np.uint8)
    cv2.line(frame, (0, 540), (CANONICAL_WIDTH - 1, 540), (45, 65, 75), 4)
    return frame


def _target_frame(
    clean_plate: NDArray[np.uint8],
    center: tuple[int, int],
    angle_degrees: float,
    scale: float,
) -> tuple[NDArray[np.uint8], NDArray[np.uint8]]:
    width = 150.0 * scale
    height = 150.0 * scale
    corners = np.array(
        [
            [-width / 2, -height / 2],
            [width / 2, -height / 2],
            [width / 2, height / 2],
            [-width / 2, height / 2],
        ],
        dtype=np.float64,
    )
    radians = math.radians(angle_degrees)
    rotation = np.array(
        [[math.cos(radians), -math.sin(radians)], [math.sin(radians), math.cos(radians)]],
        dtype=np.float64,
    )
    polygon = np.rint(corners @ rotation.T + np.asarray(center)).astype(np.int32)
    mask = np.zeros((CANONICAL_HEIGHT, CANONICAL_WIDTH), dtype=np.uint8)
    cv2.fillConvexPoly(mask, polygon, 255)

    target_layer = clean_plate.copy()
    cv2.fillConvexPoly(target_layer, polygon, (35, 35, 220))
    for fraction, color in ((1 / 3, (40, 200, 40)), (2 / 3, (220, 80, 35))):
        left = corners[0] + (corners[3] - corners[0]) * fraction
        right = corners[1] + (corners[2] - corners[1]) * fraction
        segment = np.rint(np.vstack((left, right)) @ rotation.T + np.asarray(center)).astype(
            np.int32
        )
        cv2.line(
            target_layer,
            tuple(segment[0]),
            tuple(segment[1]),
            color,
            max(8, int(18 * scale)),
        )
    cv2.polylines(target_layer, [polygon], isClosed=True, color=(15, 15, 15), thickness=5)
    frame = clean_plate.copy()
    cv2.copyTo(target_layer, mask, frame)
    return frame, mask


def _write_bgr(frame: NDArray[np.uint8], path: Path) -> None:
    Image.fromarray(np.ascontiguousarray(frame[:, :, ::-1]), mode="RGB").save(path)
