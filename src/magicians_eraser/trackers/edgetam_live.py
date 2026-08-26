from __future__ import annotations

import time
from pathlib import Path
from typing import Protocol, Self

import numpy as np
from numpy.typing import NDArray

from magicians_eraser.temporal import (
    FramePacket,
    MaskCandidate,
    MaskResult,
    TargetId,
    TargetPrompt,
    TemporalContractError,
    owned_binary_mask,
)
from magicians_eraser.trackers.edgetam import (
    DEFAULT_CHECKPOINT,
    DEFAULT_CONFIG,
    BackendCandidate,
    BackendMask,
    SegmenterStateError,
    _canonical_mask,
)


class IncrementalEdgeTAMRuntime(Protocol):
    def propose(
        self,
        frame_bgr: NDArray[np.uint8],
        prompt: TargetPrompt,
    ) -> list[BackendCandidate]: ...

    def initialize(
        self,
        frame: FramePacket,
        target_id: TargetId,
        mask: NDArray[np.bool_],
    ) -> BackendMask: ...

    def track(self, frame: FramePacket, frame_index: int) -> BackendMask: ...

    def temporal_memory_frames(self) -> int: ...

    def reset(self) -> None: ...

    def close(self) -> None: ...


class EdgeTAMLiveSegmenter:
    """Application-owned incremental EdgeTAM boundary for live frames."""

    def __init__(self, runtime: IncrementalEdgeTAMRuntime) -> None:
        self._runtime = runtime
        self._target_id: TargetId | None = None
        self._frame_index = 0
        self._frame_shape: tuple[int, int] | None = None
        self._last_frame_id = -1
        self._last_timestamp_ns = -1
        self._closed = False

    @classmethod
    def load(
        cls,
        *,
        checkpoint_path: Path = DEFAULT_CHECKPOINT,
        config_path: Path = DEFAULT_CONFIG,
        device: str = "mps",
        inference_resolution: int = 1024,
    ) -> Self:
        if not checkpoint_path.is_file():
            raise FileNotFoundError(
                f"EdgeTAM checkpoint not found: {checkpoint_path}; "
                "run python scripts/setup_models.py --backend edgetam"
            )
        if not config_path.is_file():
            raise FileNotFoundError(f"EdgeTAM config not found: {config_path}")

        from magicians_eraser.trackers.edgetam_live_runtime import PyTorchEdgeTAMLiveRuntime

        return cls(
            PyTorchEdgeTAMLiveRuntime.load(
                checkpoint_path=checkpoint_path,
                config_path=config_path,
                requested_device=device,
                inference_resolution=inference_resolution,
            )
        )

    def __enter__(self) -> Self:
        self._ensure_open()
        return self

    def __exit__(self, *exception: object) -> None:
        self.close()

    def propose(self, frame: FramePacket, prompt: TargetPrompt) -> list[MaskCandidate]:
        self._ensure_open()
        if self._target_id is not None:
            raise SegmenterStateError("reset the active Target before requesting proposals")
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
        if self._target_id is not None:
            raise SegmenterStateError("reset the active Target before initializing another")
        if not target_id:
            raise TemporalContractError("Target identity must not be empty")
        shape = _frame_shape(frame)
        mask = owned_binary_mask(initial_mask, shape)
        if not mask.any():
            raise TemporalContractError("initial Target mask must contain foreground pixels")

        started_at = time.perf_counter_ns()
        backend_result = self._runtime.initialize(frame, target_id, mask)
        result = _result(frame, 0, target_id, backend_result, _elapsed_ms(started_at))
        self._target_id = target_id
        self._frame_index = 1
        self._frame_shape = shape
        self._last_frame_id = frame.frame_id
        self._last_timestamp_ns = frame.captured_at_ns
        return result

    def track(self, frame: FramePacket) -> MaskResult:
        self._ensure_open()
        if self._target_id is None or self._frame_shape is None:
            raise SegmenterStateError("initialize a Target before tracking")
        if _frame_shape(frame) != self._frame_shape:
            raise TemporalContractError("live frame dimensions changed during Target tracking")
        if frame.frame_id <= self._last_frame_id or frame.captured_at_ns <= self._last_timestamp_ns:
            raise TemporalContractError("live frame identity and timestamp must increase")

        started_at = time.perf_counter_ns()
        backend_result = self._runtime.track(frame, self._frame_index)
        result = _result(
            frame,
            self._frame_index,
            self._target_id,
            backend_result,
            _elapsed_ms(started_at),
        )
        self._frame_index += 1
        self._last_frame_id = frame.frame_id
        self._last_timestamp_ns = frame.captured_at_ns
        return result

    def temporal_memory_frames(self) -> int:
        self._ensure_open()
        return self._runtime.temporal_memory_frames()

    def reset(self) -> None:
        self._ensure_open()
        self._runtime.reset()
        self._clear_target()

    def close(self) -> None:
        if self._closed:
            return
        self._runtime.close()
        self._clear_target()
        self._closed = True

    def _clear_target(self) -> None:
        self._target_id = None
        self._frame_index = 0
        self._frame_shape = None
        self._last_frame_id = -1
        self._last_timestamp_ns = -1

    def _ensure_open(self) -> None:
        if self._closed:
            raise SegmenterStateError("EdgeTAM live segmenter is closed")


def _result(
    frame: FramePacket,
    expected_frame_index: int,
    expected_target_id: TargetId,
    backend_result: BackendMask,
    inference_ms: float,
) -> MaskResult:
    if backend_result.frame_index != expected_frame_index:
        raise TemporalContractError(
            f"EdgeTAM returned frame index {backend_result.frame_index}; "
            f"expected {expected_frame_index}"
        )
    if backend_result.target_id != expected_target_id:
        raise TemporalContractError(
            f"EdgeTAM returned Target {backend_result.target_id!r}; expected {expected_target_id!r}"
        )
    return MaskResult(
        target_id=expected_target_id,
        frame_id=frame.frame_id,
        captured_at_ns=frame.captured_at_ns,
        mask=_canonical_mask(backend_result.mask_logits, _frame_shape(frame)),
        backend_score=backend_result.quality,
        inference_ms=inference_ms,
    )


def _frame_shape(frame: FramePacket) -> tuple[int, int]:
    return frame.bgr.shape[0], frame.bgr.shape[1]


def _elapsed_ms(started_at_ns: int) -> float:
    return (time.perf_counter_ns() - started_at_ns) / 1_000_000
