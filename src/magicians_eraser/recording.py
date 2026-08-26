from __future__ import annotations

import json
import shutil
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray
from PIL import Image

from magicians_eraser.temporal import FramePacket, TemporalContractError, owned_binary_mask

PRIVATE_DEVELOPMENT_FIXTURE_DIRECTORY = Path("local-recordings")


class RecordingError(ValueError):
    """A recorded frame source is missing or internally inconsistent."""


@dataclass(frozen=True)
class RecordedCleanPlate:
    accepted_at_ns: int
    pixels: NDArray[np.uint8]

    def __post_init__(self) -> None:
        if self.accepted_at_ns < 0:
            raise RecordingError("Clean Plate acceptance timestamp must not be negative")
        if self.pixels.dtype != np.uint8 or self.pixels.ndim != 3 or self.pixels.shape[2] != 3:
            raise RecordingError("recorded Clean Plate must be an HxWx3 uint8 BGR image")
        owned_pixels = np.ascontiguousarray(self.pixels).copy()
        owned_pixels.flags.writeable = False
        object.__setattr__(self, "pixels", owned_pixels)


@dataclass(frozen=True)
class RecordedCommand:
    command: str
    issued_at_ns: int


@dataclass(frozen=True)
class DevelopmentFixtureSource:
    """Read an explicitly recorded local camera session for deterministic replay."""

    fixture_directory: Path
    camera_metadata: Mapping[str, object]
    frames: tuple[FramePacket, ...]
    clean_plates: tuple[RecordedCleanPlate, ...]
    commands: tuple[RecordedCommand, ...]

    @classmethod
    def open(cls, directory: Path) -> DevelopmentFixtureSource:
        fixture_directory = directory.resolve()
        manifest_path = fixture_directory / "development-recording.json"
        try:
            document: Any = json.loads(manifest_path.read_text(encoding="utf-8"))
            if document["schema_version"] != 1:
                raise RecordingError("development recording schema_version must be 1")
            if document["kind"] != "development-camera-fixture":
                raise RecordingError("development recording kind is invalid")
            camera_metadata = dict(document["camera"])
            frame_entries = document["frames"]
            plate_entries = document["clean_plates"]
            command_entries = document["commands"]
        except FileNotFoundError as error:
            raise RecordingError(
                f"development recording manifest not found: {manifest_path}"
            ) from error
        except (KeyError, TypeError, json.JSONDecodeError) as error:
            raise RecordingError(
                f"invalid development recording manifest: {manifest_path}"
            ) from error

        try:
            frames = tuple(
                FramePacket(
                    frame_id=int(entry["frame_id"]),
                    captured_at_ns=int(entry["captured_at_ns"]),
                    bgr=_read_bgr_png(
                        _development_fixture_path(fixture_directory, str(entry["file"]))
                    ),
                )
                for entry in frame_entries
            )
            clean_plates = tuple(
                RecordedCleanPlate(
                    accepted_at_ns=int(entry["accepted_at_ns"]),
                    pixels=_read_bgr_png(
                        _development_fixture_path(fixture_directory, str(entry["file"]))
                    ),
                )
                for entry in plate_entries
            )
            commands = tuple(
                RecordedCommand(str(entry["command"]), int(entry["issued_at_ns"]))
                for entry in command_entries
            )
        except (KeyError, OSError, TypeError, ValueError, TemporalContractError) as error:
            raise RecordingError(f"invalid development recording contents: {error}") from error

        _validate_development_fixture(frames, clean_plates, commands)
        return cls(fixture_directory, camera_metadata, frames, clean_plates, commands)


class _DevelopmentFixtureRecorder:
    """Persist an explicitly requested local camera fixture only after a clean close."""

    def __init__(self, directory: Path, *, session_metadata: Mapping[str, object]) -> None:
        self._directory = directory.resolve()
        if self._directory.exists():
            raise RecordingError(f"development fixture directory already exists: {self._directory}")
        self._work_directory = self._directory.with_name(f".{self._directory.name}.part")
        if self._work_directory.exists():
            raise RecordingError(
                f"unfinished development fixture directory already exists: {self._work_directory}"
            )
        self._work_directory.mkdir(parents=True)
        (self._work_directory / "frames").mkdir()
        (self._work_directory / "clean-plates").mkdir()
        self._session_metadata = dict(session_metadata)
        self._frames: list[dict[str, str | int]] = []
        self._clean_plates: list[dict[str, object]] = []
        self._commands: list[dict[str, str | int]] = []
        self._recorded_frame_ids: set[int] = set()
        self._closed = False

    @property
    def directory(self) -> Path:
        return self._directory

    @property
    def closed(self) -> bool:
        return self._closed

    def record_frame(self, frame: FramePacket) -> None:
        self._require_open()
        if frame.frame_id in self._recorded_frame_ids:
            raise RecordingError(f"development fixture has duplicate frame {frame.frame_id}")
        relative_path = Path("frames") / f"{frame.frame_id:010d}.png"
        _write_bgr_png(frame.bgr, self._work_directory / relative_path)
        self._recorded_frame_ids.add(frame.frame_id)
        self._frames.append(
            {
                "file": str(relative_path),
                "frame_id": frame.frame_id,
                "captured_at_ns": frame.captured_at_ns,
            }
        )

    def record_clean_plate(self, clean_plate: NDArray[np.uint8], *, accepted_at_ns: int) -> None:
        self._require_open()
        relative_path = Path("clean-plates") / f"{len(self._clean_plates):04d}.png"
        _write_bgr_png(clean_plate, self._work_directory / relative_path)
        self._clean_plates.append({"file": str(relative_path), "accepted_at_ns": accepted_at_ns})

    def record_command(self, command: str, *, issued_at_ns: int) -> None:
        self._require_open()
        self._commands.append({"command": command, "issued_at_ns": issued_at_ns})

    def close(self) -> None:
        self._require_open()
        manifest_path = self._work_directory / "development-recording.json"
        temporary_manifest = manifest_path.with_name(f".{manifest_path.name}.part")
        document = {
            "schema_version": 1,
            "kind": "development-camera-fixture",
            "local_only": True,
            "camera": self._session_metadata,
            "frames": self._frames,
            "clean_plates": self._clean_plates,
            "commands": self._commands,
        }
        try:
            temporary_manifest.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")
            temporary_manifest.replace(manifest_path)
            self._work_directory.replace(self._directory)
        finally:
            temporary_manifest.unlink(missing_ok=True)
        self._closed = True

    def abort(self) -> None:
        if self._closed:
            return
        shutil.rmtree(self._work_directory, ignore_errors=True)
        self._closed = True

    def _require_open(self) -> None:
        if self._closed:
            raise RecordingError("development fixture recorder is already closed")


def curate_development_fixture(source: Path, destination: Path, *, consent_confirmed: bool) -> None:
    """Copy a personal fixture to a shared location after an explicit consent confirmation."""

    if not consent_confirmed:
        raise RecordingError("curating a fixture requires --confirm-consent")
    source_directory = source.resolve()
    destination_directory = destination.resolve()
    if destination_directory.exists():
        raise RecordingError(f"curated fixture directory already exists: {destination_directory}")
    if destination_directory.is_relative_to(source_directory):
        raise RecordingError("curated fixture destination must be outside the personal fixture")
    manifest_path = source_directory / "development-recording.json"
    try:
        manifest: Any = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise RecordingError(f"invalid development fixture: {manifest_path}") from error
    if manifest.get("kind") != "development-camera-fixture":
        raise RecordingError("only development camera fixtures can be curated")
    shutil.copytree(source_directory, destination_directory)


def _write_bgr_png(image: NDArray[np.uint8], path: Path) -> None:
    rgb = np.ascontiguousarray(image[:, :, ::-1])
    Image.fromarray(rgb, mode="RGB").save(path)


def _read_bgr_png(path: Path) -> NDArray[np.uint8]:
    rgb = np.asarray(Image.open(path).convert("RGB"), dtype=np.uint8)
    return np.ascontiguousarray(rgb[:, :, ::-1])


def _development_fixture_path(root: Path, relative_name: str) -> Path:
    candidate = (root / relative_name).resolve()
    if not candidate.is_relative_to(root):
        raise RecordingError(
            f"development recording path leaves fixture directory: {relative_name}"
        )
    if candidate.suffix.lower() != ".png":
        raise RecordingError("development recording images must be PNG files")
    return candidate


def _validate_development_fixture(
    frames: tuple[FramePacket, ...],
    clean_plates: tuple[RecordedCleanPlate, ...],
    commands: tuple[RecordedCommand, ...],
) -> None:
    if not frames:
        raise RecordingError("development recording must contain at least one frame")
    expected_shape = frames[0].bgr.shape
    previous_frame_id = -1
    previous_capture_ns = -1
    for frame in frames:
        if frame.bgr.shape != expected_shape:
            raise RecordingError("development recording frames must have one geometry")
        if frame.frame_id <= previous_frame_id:
            raise RecordingError("development recording frame identities must increase")
        if frame.captured_at_ns <= previous_capture_ns:
            raise RecordingError("development recording capture timestamps must increase")
        previous_frame_id = frame.frame_id
        previous_capture_ns = frame.captured_at_ns
    if any(plate.pixels.shape != expected_shape for plate in clean_plates):
        raise RecordingError("recorded Clean Plates must match frame geometry")
    if any(not command.command for command in commands):
        raise RecordingError("recorded commands must not be empty")
    if any(
        current.issued_at_ns < previous.issued_at_ns
        for previous, current in zip(commands, commands[1:])
    ):
        raise RecordingError("recorded command timestamps must not decrease")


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
