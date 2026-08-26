from __future__ import annotations

import contextlib
import gc
from collections.abc import Iterator
from pathlib import Path
from typing import Any, Self

import numpy as np
import torch
from hydra.utils import instantiate
from numpy.typing import NDArray
from omegaconf import OmegaConf
from sam2.sam2_image_predictor import SAM2ImagePredictor  # type: ignore[import-untyped]

from magicians_eraser.recording import RecordedFrameSource
from magicians_eraser.temporal import TargetId, TargetPrompt
from magicians_eraser.trackers.edgetam import BackendCandidate, BackendMask


class EdgeTAMRuntimeError(RuntimeError):
    """The external EdgeTAM predictor returned an unusable result."""


class PyTorchEdgeTAMRuntime:
    """Owns EdgeTAM model objects, tensors, temporal memory, and device cleanup."""

    def __init__(self, predictor: Any, inference_state: Any, device: torch.device) -> None:
        self._predictor = predictor
        self._inference_state = inference_state
        self._device = device
        self._target_id: TargetId | None = None
        self._propagation: Iterator[tuple[int, list[str], torch.Tensor]] | None = None

    @classmethod
    def load(
        cls,
        source: RecordedFrameSource,
        *,
        checkpoint_path: Path,
        config_path: Path,
        requested_device: str,
    ) -> Self:
        device = _select_device(requested_device)
        configuration = OmegaConf.load(config_path)
        predictor: Any = instantiate(configuration.model, _recursive_=True)
        checkpoint: Any = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        try:
            state_dict = checkpoint["model"]
        except (KeyError, TypeError) as error:
            raise EdgeTAMRuntimeError(
                f"EdgeTAM checkpoint has no model state: {checkpoint_path}"
            ) from error
        missing, unexpected = predictor.load_state_dict(state_dict)
        if missing or unexpected:
            raise EdgeTAMRuntimeError(
                "EdgeTAM checkpoint does not match the pinned configuration: "
                f"missing={list(missing)}, unexpected={list(unexpected)}"
            )
        predictor = predictor.to(device)
        predictor.eval()
        with torch.inference_mode(), _autocast(device):
            inference_state = predictor.init_state(
                str(source.frame_directory),
                offload_video_to_cpu=True,
                offload_state_to_cpu=device.type == "cpu",
                async_loading_frames=False,
            )
        return cls(predictor, inference_state, device)

    def propose(self, frame_bgr: NDArray[np.uint8], prompt: TargetPrompt) -> list[BackendCandidate]:
        return _propose_candidates(
            self._require_predictor(),
            self._device,
            frame_bgr,
            prompt,
        )

    def initialize(self, target_id: TargetId, mask: NDArray[np.bool_]) -> BackendMask:
        predictor, inference_state = self._require_session()
        with torch.inference_mode(), _autocast(self._device):
            raw = predictor.add_new_mask(
                inference_state=inference_state,
                frame_idx=0,
                obj_id=target_id,
                mask=mask,
            )
        self._target_id = target_id
        self._propagation = None
        return _unpack_mask(raw, target_id, quality=None)

    def track(self, frame_index: int) -> BackendMask:
        predictor, inference_state = self._require_session()
        target_id = self._target_id
        if target_id is None:
            raise EdgeTAMRuntimeError("initialize a Target before propagation")
        if self._propagation is None:
            self._propagation = iter(predictor.propagate_in_video(inference_state))

        with torch.inference_mode(), _autocast(self._device):
            for raw in self._propagation:
                result = _unpack_mask(raw, target_id, quality=None)
                if result.frame_index == frame_index:
                    return result
                if result.frame_index > frame_index:
                    break
        raise EdgeTAMRuntimeError(f"EdgeTAM did not return recorded frame index {frame_index}")

    def reset(self) -> None:
        predictor, inference_state = self._require_session()
        predictor.reset_state(inference_state)
        self._target_id = None
        self._propagation = None

    def close(self) -> None:
        if self._predictor is None:
            return
        if self._inference_state is not None:
            self._predictor.reset_state(self._inference_state)
        self._target_id = None
        self._propagation = None
        self._inference_state = None
        self._predictor.to("cpu")
        self._predictor = None
        gc.collect()
        if self._device.type == "mps":
            torch.mps.empty_cache()
        elif self._device.type == "cuda":
            torch.cuda.empty_cache()

    def _require_predictor(self) -> Any:
        if self._predictor is None:
            raise EdgeTAMRuntimeError("EdgeTAM runtime is closed")
        return self._predictor

    def _require_session(self) -> tuple[Any, Any]:
        predictor = self._require_predictor()
        if self._inference_state is None:
            raise EdgeTAMRuntimeError("EdgeTAM runtime is closed")
        return predictor, self._inference_state


def _unpack_mask(
    raw: tuple[int, list[str], torch.Tensor],
    target_id: TargetId,
    *,
    quality: float | None,
) -> BackendMask:
    frame_index, object_ids, mask_logits = raw
    try:
        object_index = list(object_ids).index(target_id)
    except ValueError as error:
        raise EdgeTAMRuntimeError(f"EdgeTAM result omitted active Target {target_id!r}") from error
    logits = mask_logits[object_index].detach().float().cpu().numpy()
    return BackendMask(
        int(frame_index),
        target_id,
        np.asarray(logits, dtype=np.float32),
        quality,
    )


def _propose_candidates(
    predictor: Any,
    device: torch.device,
    frame_bgr: NDArray[np.uint8],
    prompt: TargetPrompt,
) -> list[BackendCandidate]:
    image_predictor = SAM2ImagePredictor(predictor)
    rgb = np.ascontiguousarray(frame_bgr[:, :, ::-1])
    with torch.inference_mode(), _autocast(device):
        image_predictor.set_image(rgb)
        masks, scores, _ = image_predictor.predict(
            point_coords=prompt.points_xy,
            point_labels=prompt.point_labels,
            box=prompt.box_xyxy,
            multimask_output=True,
        )
    image_predictor.reset_predictor()
    return [
        BackendCandidate(np.asarray(mask, dtype=np.float32), float(score))
        for mask, score in zip(masks, scores, strict=True)
    ]


def _select_device(requested: str) -> torch.device:
    if requested == "auto":
        if torch.backends.mps.is_available():
            return torch.device("mps")
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")
    if requested not in {"cpu", "mps", "cuda"}:
        raise EdgeTAMRuntimeError(f"unsupported EdgeTAM device: {requested}")
    device = torch.device(requested)
    if requested == "mps" and not torch.backends.mps.is_available():
        raise EdgeTAMRuntimeError("PyTorch MPS is not available")
    if requested == "cuda" and not torch.cuda.is_available():
        raise EdgeTAMRuntimeError("PyTorch CUDA is not available")
    return device


def _autocast(device: torch.device) -> contextlib.AbstractContextManager[None]:
    if device.type == "cuda":
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()
