from __future__ import annotations

from collections.abc import Sequence

import torch
from timm.models import create_model


class EdgeTAMBackbone(torch.nn.Module):
    """RepViT feature backbone that never fetches separate pretrained weights."""

    def __init__(self, name: str, features: Sequence[str]) -> None:
        super().__init__()
        output_indices = tuple(int(feature.removeprefix("layer")) for feature in features)
        self.body = create_model(
            name,
            pretrained=False,
            in_chans=3,
            features_only=True,
            out_indices=output_indices,
        )
        self.channel_list: list[int] = list(self.body.feature_info.channels())[::-1]

    def forward(self, tensor: torch.Tensor) -> list[torch.Tensor]:
        return list(self.body(tensor))
