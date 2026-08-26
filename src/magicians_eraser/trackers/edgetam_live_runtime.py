from __future__ import annotations

import contextlib
import gc
from collections import OrderedDict
from pathlib import Path
from typing import Any, Self

import numpy as np
import torch
import torch.nn.functional as functional
from hydra.utils import instantiate
from numpy.typing import NDArray
from omegaconf import DictConfig, OmegaConf

from magicians_eraser.temporal import FramePacket, TargetId, TargetPrompt
from magicians_eraser.trackers.edgetam import BackendCandidate, BackendMask
from magicians_eraser.trackers.edgetam_runtime import (
    EdgeTAMRuntimeError,
    _propose_candidates,
    _unpack_mask,
)

RGB_MEAN: torch.Tensor = torch.tensor((0.485, 0.456, 0.406), dtype=torch.float32)[:, None, None]
RGB_STD: torch.Tensor = torch.tensor((0.229, 0.224, 0.225), dtype=torch.float32)[:, None, None]


class PyTorchEdgeTAMLiveRuntime:
    """Feeds in-memory live frames into EdgeTAM while bounding retained temporal state."""

    def __init__(
        self,
        predictor: Any,
        device: torch.device,
        inference_resolution: int,
    ) -> None:
        self._predictor = predictor
        self._device = device
        self._inference_resolution = inference_resolution
        self._state: dict[str, Any] | None = None
        self._target_id: TargetId | None = None

    @classmethod
    def load(
        cls,
        *,
        checkpoint_path: Path,
        config_path: Path,
        requested_device: str,
        inference_resolution: int,
    ) -> Self:
        if inference_resolution not in {256, 512, 768, 1024}:
            raise EdgeTAMRuntimeError(
                "tested EdgeTAM inference resolutions are 1024, 768, 512, and 256"
            )
        device = _select_mps_device(requested_device)
        configuration = OmegaConf.load(config_path)
        if not isinstance(configuration, DictConfig):
            raise EdgeTAMRuntimeError(f"EdgeTAM configuration must be a mapping: {config_path}")
        _set_inference_resolution(configuration, inference_resolution)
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
        return cls(predictor, device, inference_resolution)

    def initialize(
        self,
        frame: FramePacket,
        target_id: TargetId,
        mask: NDArray[np.bool_],
    ) -> BackendMask:
        predictor = self._require_predictor()
        if self._state is not None:
            raise EdgeTAMRuntimeError("reset the live EdgeTAM state before initialization")
        state = _new_live_state(
            predictor,
            frame,
            device=self._device,
            inference_resolution=self._inference_resolution,
        )
        with torch.inference_mode(), _autocast(self._device):
            raw = predictor.add_new_mask(
                inference_state=state,
                frame_idx=0,
                obj_id=target_id,
                mask=mask,
            )
        self._state = state
        self._target_id = target_id
        return _unpack_mask(raw, target_id, quality=None)

    def propose(
        self,
        frame_bgr: NDArray[np.uint8],
        prompt: TargetPrompt,
    ) -> list[BackendCandidate]:
        if self._state is not None:
            raise EdgeTAMRuntimeError("reset live state before requesting proposals")
        return _propose_candidates(
            self._require_predictor(),
            self._device,
            frame_bgr,
            prompt,
        )

    def track(self, frame: FramePacket, frame_index: int) -> BackendMask:
        predictor, state, target_id = self._require_session()
        images = _images(state)
        if frame_index != len(images):
            raise EdgeTAMRuntimeError(f"expected live frame index {len(images)}, got {frame_index}")
        images.append(_model_frame(frame.bgr, self._inference_resolution))
        state["num_frames"] = len(images)

        with torch.inference_mode(), _autocast(self._device):
            if not state["tracking_has_started"]:
                predictor.propagate_in_video_preflight(state)
            output = state["output_dict"]
            current_out, mask_logits = predictor._run_single_frame_inference(
                inference_state=state,
                output_dict=output,
                frame_idx=frame_index,
                batch_size=predictor._get_obj_num(state),
                is_init_cond_frame=False,
                point_inputs=None,
                mask_inputs=None,
                reverse=False,
                run_mem_encoder=True,
            )
            output["non_cond_frame_outputs"][frame_index] = current_out
            predictor._add_output_per_object(
                state,
                frame_index,
                current_out,
                "non_cond_frame_outputs",
            )
            state["frames_already_tracked"][frame_index] = {"reverse": False}
            _, video_masks = predictor._get_orig_video_res_output(state, mask_logits)
            raw = frame_index, state["obj_ids"], video_masks
        result = _unpack_mask(raw, target_id, quality=None)
        if result.frame_index != frame_index:
            raise EdgeTAMRuntimeError(
                f"EdgeTAM returned live frame index {result.frame_index}; expected {frame_index}"
            )
        self._prune(frame_index)
        return result

    def temporal_memory_frames(self) -> int:
        if self._state is None:
            return 0
        state = self._state
        retained: set[int] = set()
        output = state["output_dict"]
        retained.update(output["cond_frame_outputs"])
        retained.update(output["non_cond_frame_outputs"])
        for temporary in state["temp_output_dict_per_obj"].values():
            retained.update(temporary["cond_frame_outputs"])
            retained.update(temporary["non_cond_frame_outputs"])
        return len(retained)

    def reset(self) -> None:
        if self._state is not None:
            self._require_predictor().reset_state(self._state)
        self._state = None
        self._target_id = None

    def close(self) -> None:
        if self._predictor is None:
            return
        self.reset()
        self._predictor.to("cpu")
        self._predictor = None
        gc.collect()
        torch.mps.empty_cache()

    def _prune(self, current_frame_index: int) -> None:
        predictor, state, _ = self._require_session()
        history_frames = max(
            int(predictor.num_maskmem) - 1,
            int(predictor.max_obj_ptrs_in_encoder) - 1,
        )
        oldest_required = max(1, current_frame_index - history_frames + 1)
        output = state["output_dict"]
        _discard_older(output["non_cond_frame_outputs"], oldest_required)
        for per_object in state["output_dict_per_obj"].values():
            _discard_older(per_object["non_cond_frame_outputs"], oldest_required)
        _discard_older(state["frames_already_tracked"], oldest_required)
        _images(state).discard_before(current_frame_index)

    def _require_predictor(self) -> Any:
        if self._predictor is None:
            raise EdgeTAMRuntimeError("EdgeTAM live runtime is closed")
        return self._predictor

    def _require_session(self) -> tuple[Any, dict[str, Any], TargetId]:
        predictor = self._require_predictor()
        if self._state is None or self._target_id is None:
            raise EdgeTAMRuntimeError("initialize a Target before live propagation")
        return predictor, self._state, self._target_id


class _LiveImages:
    def __init__(self, first: torch.Tensor) -> None:
        self._frames: dict[int, torch.Tensor] = {0: first}
        self._count = 1

    def __len__(self) -> int:
        return self._count

    def __getitem__(self, frame_index: int) -> torch.Tensor:
        try:
            return self._frames[frame_index]
        except KeyError as error:
            raise EdgeTAMRuntimeError(
                f"EdgeTAM requested discarded live frame {frame_index}"
            ) from error

    def append(self, frame: torch.Tensor) -> None:
        self._frames[self._count] = frame
        self._count += 1

    def discard_before(self, frame_index: int) -> None:
        for old_index in tuple(self._frames):
            if old_index < frame_index:
                del self._frames[old_index]


def _new_live_state(
    predictor: Any,
    frame: FramePacket,
    *,
    device: torch.device,
    inference_resolution: int,
) -> dict[str, Any]:
    images = _LiveImages(_model_frame(frame.bgr, inference_resolution))
    height, width = frame.bgr.shape[:2]
    state: dict[str, Any] = {
        "images": images,
        "num_frames": 1,
        "offload_video_to_cpu": True,
        "offload_state_to_cpu": False,
        "video_height": height,
        "video_width": width,
        "device": device,
        "storage_device": device,
        "point_inputs_per_obj": {},
        "mask_inputs_per_obj": {},
        "cached_features": {},
        "constants": {},
        "obj_id_to_idx": OrderedDict(),
        "obj_idx_to_id": OrderedDict(),
        "obj_ids": [],
        "output_dict": {"cond_frame_outputs": {}, "non_cond_frame_outputs": {}},
        "output_dict_per_obj": {},
        "temp_output_dict_per_obj": {},
        "consolidated_frame_inds": {
            "cond_frame_outputs": set(),
            "non_cond_frame_outputs": set(),
        },
        "tracking_has_started": False,
        "frames_already_tracked": {},
    }
    with torch.inference_mode(), _autocast(device):
        predictor._get_image_feature(state, frame_idx=0, batch_size=1)
    return state


def _model_frame(frame_bgr: NDArray[np.uint8], resolution: int) -> torch.Tensor:
    rgb = np.ascontiguousarray(frame_bgr[:, :, ::-1])
    tensor = torch.from_numpy(rgb).permute(2, 0, 1).to(dtype=torch.float32) / 255.0
    tensor = functional.interpolate(
        tensor[None],
        size=(resolution, resolution),
        mode="bilinear",
        align_corners=False,
        antialias=True,
    )[0]
    normalized: torch.Tensor = (tensor - RGB_MEAN) / RGB_STD
    return normalized


def _set_inference_resolution(configuration: DictConfig, resolution: int) -> None:
    OmegaConf.update(configuration, "model.image_size", resolution)
    cross_q_sizes = OmegaConf.select(
        configuration,
        "model.memory_attention.layer.cross_attention.q_sizes",
    )
    if cross_q_sizes is not None:
        OmegaConf.update(
            configuration,
            "model.memory_attention.layer.self_attention.feat_sizes",
            [resolution // 32, resolution // 32],
        )
        OmegaConf.update(
            configuration,
            "model.memory_attention.layer.cross_attention.q_sizes",
            [resolution // 16, resolution // 16],
        )
    else:
        feature_size = [resolution // 16, resolution // 16]
        OmegaConf.update(
            configuration,
            "model.memory_attention.layer.self_attention.feat_sizes",
            feature_size,
        )
        OmegaConf.update(
            configuration,
            "model.memory_attention.layer.cross_attention.feat_sizes",
            feature_size,
        )


def _select_mps_device(requested: str) -> torch.device:
    if requested != "mps":
        raise EdgeTAMRuntimeError("live M2 qualification requires --device mps")
    if not torch.backends.mps.is_available():
        raise EdgeTAMRuntimeError("PyTorch MPS is not available")
    return torch.device("mps")


def _autocast(device: torch.device) -> contextlib.AbstractContextManager[None]:
    return contextlib.nullcontext()


def _images(state: dict[str, Any]) -> _LiveImages:
    images = state["images"]
    if not isinstance(images, _LiveImages):
        raise EdgeTAMRuntimeError("live EdgeTAM state has an invalid frame store")
    return images


def _discard_older(mapping: dict[int, Any], oldest_required: int) -> None:
    for frame_index in tuple(mapping):
        if frame_index < oldest_required:
            del mapping[frame_index]
