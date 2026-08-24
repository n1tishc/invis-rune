from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, Self

import numpy as np
from numpy.typing import NDArray
from PIL import Image

from magicians_eraser.recording import RecordedFrameSource
from magicians_eraser.temporal import (
    FramePacket,
    MaskCandidate,
    MaskResult,
    TargetId,
    TargetPrompt,
    TemporalContractError,
    owned_binary_mask,
)

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CHECKPOINT = PROJECT_ROOT / ".models" / "edgetam" / "edgetam.pt"
DEFAULT_CONFIG = PROJECT_ROOT / "config" / "edgetam.yaml"


class SegmenterStateError(RuntimeError):
    """An operation is not valid in the adapter's current lifecycle."""


@dataclass(frozen=True)
class BackendMask:
    frame_index: int
    target_id: str
    mask_logits: NDArray[np.float32]
    quality: float | None


@dataclass(frozen=True)
class BackendCandidate:
    mask: NDArray[np.float32]
    quality: float | None


class EdgeTAMRuntime(Protocol):
    def propose(
        self, frame_bgr: NDArray[np.uint8], prompt: TargetPrompt
    ) -> list[BackendCandidate]: ...

    def initialize(self, target_id: TargetId, mask: NDArray[np.bool_]) -> BackendMask: ...

    def track(self, frame_index: int) -> BackendMask: ...

    def reset(self) -> None: ...

    def close(self) -> None: ...


class EdgeTAMRecordedSegmenter:
    """Application-owned EdgeTAM boundary for an immutable recorded sequence."""

    def __init__(self, source: RecordedFrameSource, runtime: EdgeTAMRuntime) -> None:
        self._source = source
        self._runtime = runtime
        self._active_target_id: TargetId | None = None
        self._next_frame_index = 0
        self._closed = False

    @classmethod
    def load(
        cls,
        source: RecordedFrameSource,
        *,
        checkpoint_path: Path = DEFAULT_CHECKPOINT,
        config_path: Path = DEFAULT_CONFIG,
        device: str = "auto",
    ) -> EdgeTAMRecordedSegmenter:
        if not checkpoint_path.is_file():
            raise FileNotFoundError(
                f"EdgeTAM checkpoint not found: {checkpoint_path}; "
                "run python scripts/setup_models.py --backend edgetam"
            )
        if not config_path.is_file():
            raise FileNotFoundError(f"EdgeTAM config not found: {config_path}")

        from magicians_eraser.trackers.edgetam_runtime import PyTorchEdgeTAMRuntime

        runtime = PyTorchEdgeTAMRuntime.load(
            source,
            checkpoint_path=checkpoint_path,
            config_path=config_path,
            requested_device=device,
        )
        return cls(source, runtime)

    def __enter__(self) -> Self:
        self._ensure_open()
        return self

    def __exit__(self, *exception: object) -> None:
        self.close()

    def propose(self, frame: FramePacket, prompt: TargetPrompt) -> list[MaskCandidate]:
        self._ensure_open()
        self._frame_index(frame)
        shape = _frame_shape(frame)
        return [
            MaskCandidate(_canonical_mask(candidate.mask, shape), candidate.quality)
            for candidate in self._runtime.propose(frame.bgr, prompt)
        ]

    def initialize(
        self,
        frame: FramePacket,
        target_id: TargetId,
        initial_mask: NDArray[np.bool_],
    ) -> MaskResult:
        self._ensure_open()
        frame_index = self._frame_index(frame)
        if frame_index != 0:
            raise SegmenterStateError("recorded Target initialization must use the first frame")
        if self._active_target_id is not None:
            raise SegmenterStateError("reset the active Target before initializing another")
        if not target_id:
            raise TemporalContractError("Target identity must not be empty")
        mask = owned_binary_mask(initial_mask, _frame_shape(frame))
        if not mask.any():
            raise TemporalContractError("initial Target mask must contain foreground pixels")

        started_at = time.perf_counter_ns()
        backend_result = self._runtime.initialize(target_id, mask)
        inference_ms = _elapsed_ms(started_at)
        result = self._mask_result(
            frame,
            frame_index,
            target_id,
            backend_result,
            inference_ms,
        )
        self._active_target_id = target_id
        self._next_frame_index = 1
        return result

    def track(self, frame: FramePacket) -> MaskResult:
        self._ensure_open()
        if self._active_target_id is None:
            raise SegmenterStateError("initialize a Target before tracking")
        frame_index = self._frame_index(frame)
        if frame_index != self._next_frame_index:
            raise SegmenterStateError(
                f"expected recorded frame index {self._next_frame_index}, got {frame_index}"
            )

        started_at = time.perf_counter_ns()
        backend_result = self._runtime.track(frame_index)
        inference_ms = _elapsed_ms(started_at)
        result = self._mask_result(
            frame,
            frame_index,
            self._active_target_id,
            backend_result,
            inference_ms,
        )
        self._next_frame_index += 1
        return result

    def reset(self) -> None:
        self._ensure_open()
        self._runtime.reset()
        self._active_target_id = None
        self._next_frame_index = 0

    def close(self) -> None:
        if self._closed:
            return
        self._runtime.close()
        self._active_target_id = None
        self._next_frame_index = 0
        self._closed = True

    def _frame_index(self, frame: FramePacket) -> int:
        for index, recorded in enumerate(self._source.frames):
            if (
                recorded.frame_id == frame.frame_id
                and recorded.captured_at_ns == frame.captured_at_ns
            ):
                if recorded.bgr.shape != frame.bgr.shape:
                    break
                return index
        raise TemporalContractError(
            f"frame {frame.frame_id} at {frame.captured_at_ns} is not in this recording"
        )

    def _mask_result(
        self,
        frame: FramePacket,
        expected_frame_index: int,
        expected_target: TargetId,
        backend_result: BackendMask,
        inference_ms: float,
    ) -> MaskResult:
        if backend_result.frame_index != expected_frame_index:
            raise TemporalContractError(
                f"EdgeTAM returned frame index {backend_result.frame_index}; "
                f"expected {expected_frame_index}"
            )
        if backend_result.target_id != expected_target:
            raise TemporalContractError(
                f"EdgeTAM returned Target {backend_result.target_id!r}; "
                f"expected {expected_target!r}"
            )
        mask = _canonical_mask(backend_result.mask_logits, _frame_shape(frame))
        return MaskResult(
            target_id=backend_result.target_id,
            frame_id=frame.frame_id,
            captured_at_ns=frame.captured_at_ns,
            mask=mask,
            backend_score=backend_result.quality,
            inference_ms=inference_ms,
        )

    def _ensure_open(self) -> None:
        if self._closed:
            raise SegmenterStateError("EdgeTAM segmenter is closed")


def _canonical_mask(logits: NDArray[np.float32], shape: tuple[int, int]) -> NDArray[np.bool_]:
    squeezed = np.squeeze(logits)
    if squeezed.ndim != 2:
        raise TemporalContractError(f"EdgeTAM mask must reduce to 2D, got {logits.shape}")
    binary = np.asarray(squeezed > 0, dtype=np.uint8)
    if binary.shape != shape:
        binary = np.asarray(
            Image.fromarray(binary, mode="L").resize(
                (shape[1], shape[0]), resample=Image.Resampling.NEAREST
            ),
            dtype=np.uint8,
        )
    return owned_binary_mask(binary, shape)


def _frame_shape(frame: FramePacket) -> tuple[int, int]:
    return frame.bgr.shape[0], frame.bgr.shape[1]


def _elapsed_ms(started_at_ns: int) -> float:
    return (time.perf_counter_ns() - started_at_ns) / 1_000_000
