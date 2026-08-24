from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray
from PIL import Image

from magicians_eraser.temporal import FramePacket, TemporalContractError, owned_binary_mask


class RecordingError(ValueError):
    """A recorded frame source is missing or internally inconsistent."""


@dataclass(frozen=True)
class RecordedFrameSource:
    fixture_id: str
    target_id: str
    fixture_directory: Path
    frame_directory: Path
    frames: tuple[FramePacket, ...]
    initial_mask: NDArray[np.bool_]

    @classmethod
    def open(cls, directory: Path) -> RecordedFrameSource:
        fixture_root = directory.resolve()
        manifest_path = fixture_root / "recording.json"
        try:
            document: Any = json.loads(manifest_path.read_text(encoding="utf-8"))
            if document["schema_version"] != 1:
                raise RecordingError("recording schema_version must be 1")
            frame_entries = document["frames"]
            fixture_id = str(document["fixture_id"])
            target_id = str(document["target_id"])
            mask_path = _fixture_path(fixture_root, str(document["initial_mask"]))
        except FileNotFoundError as error:
            raise RecordingError(f"recording manifest not found: {manifest_path}") from error
        except (KeyError, TypeError, json.JSONDecodeError) as error:
            raise RecordingError(f"invalid recording manifest: {manifest_path}") from error

        if not frame_entries:
            raise RecordingError("recording must contain at least one frame")

        packets: list[FramePacket] = []
        frame_paths: list[Path] = []
        try:
            for entry in frame_entries:
                frame_path = _fixture_path(fixture_root, str(entry["file"]))
                frame_paths.append(frame_path)
                rgb = np.asarray(Image.open(frame_path).convert("RGB"), dtype=np.uint8)
                packets.append(
                    FramePacket(
                        frame_id=int(entry["frame_id"]),
                        captured_at_ns=int(entry["captured_at_ns"]),
                        bgr=rgb[:, :, ::-1],
                    )
                )
            raw_mask = np.asarray(Image.open(mask_path).convert("L"), dtype=np.uint8) > 0
            initial_mask = owned_binary_mask(
                raw_mask,
                (packets[0].bgr.shape[0], packets[0].bgr.shape[1]),
            )
            if not initial_mask.any():
                raise RecordingError("initial Target mask must contain foreground pixels")
        except (OSError, KeyError, TypeError, ValueError, TemporalContractError) as error:
            raise RecordingError(f"invalid recording contents: {error}") from error

        _validate_sequence(packets, frame_paths)
        frame_directory = _common_frame_directory(frame_paths)
        return cls(
            fixture_id,
            target_id,
            fixture_root,
            frame_directory,
            tuple(packets),
            initial_mask,
        )


def _fixture_path(root: Path, relative_name: str) -> Path:
    candidate = (root / relative_name).resolve()
    if not candidate.is_relative_to(root):
        raise RecordingError(f"recording path leaves fixture directory: {relative_name}")
    return candidate


def _validate_sequence(packets: list[FramePacket], frame_paths: list[Path]) -> None:
    expected_shape = packets[0].bgr.shape
    previous_frame_id = -1
    previous_timestamp = -1
    for packet in packets:
        if packet.bgr.shape != expected_shape:
            raise RecordingError("all recorded frames must have the same dimensions")
        if packet.frame_id <= previous_frame_id:
            raise RecordingError("recorded frame identities must increase")
        if packet.captured_at_ns <= previous_timestamp:
            raise RecordingError("recorded capture timestamps must increase")
        previous_frame_id = packet.frame_id
        previous_timestamp = packet.captured_at_ns

    numeric_stems = [path.stem for path in frame_paths]
    if any(not stem.isdigit() for stem in numeric_stems):
        raise RecordingError("EdgeTAM recording frames must use numeric JPEG names")
    if any(path.suffix.lower() not in {".jpg", ".jpeg"} for path in frame_paths):
        raise RecordingError("EdgeTAM recording frames must be JPEG files")

    parent = frame_paths[0].parent
    model_order = sorted(
        (
            path.resolve()
            for path in parent.iterdir()
            if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg"}
        ),
        key=lambda path: int(path.stem) if path.stem.isdigit() else -1,
    )
    if frame_paths != model_order:
        raise RecordingError(
            "manifest frames must exactly match the numeric JPEG files in EdgeTAM model order"
        )


def _common_frame_directory(frame_paths: list[Path]) -> Path:
    parent = frame_paths[0].parent
    if any(path.parent != parent for path in frame_paths):
        raise RecordingError("all recorded frames must share one directory")
    return parent
