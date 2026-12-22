"""StreamVGGT geometry encoder implementation."""

from contextlib import nullcontext
from dataclasses import dataclass
from typing import List, Optional, Tuple

import torch

from .base import BaseGeometryEncoder, GeometryEncoderConfig
from ..streamvggt.utils.pose_enc import pose_encoding_to_extri_intri
from ..streamvggt.utils.geometry import unproject_depth_map_to_point_map


@dataclass
class StreamVGGTKVCache:
    """Full global-attention history for one video, owned by the inference request."""

    past_key_values: Optional[List[Optional[Tuple[torch.Tensor, torch.Tensor]]]] = None
    frame_size: Optional[Tuple[int, int]] = None
    num_frames: int = 0


class StreamVGGTEncoder(BaseGeometryEncoder):
    """StreamVGGT geometry encoder wrapper."""
    
    def __init__(self, config: GeometryEncoderConfig):
        super().__init__(config)
        
        # Lazy import to avoid circular dependencies
        from ..streamvggt.models.streamvggt import StreamVGGT

        # Initialize StreamVGGT model
        self.streamvggt = StreamVGGT(enable_camera=True, enable_point=True, enable_depth=True, enable_track=False)
        
        # Freeze parameters if required
        if self.freeze_encoder:
            for param in self.streamvggt.parameters():
                param.requires_grad = False

        self.reference_frame = config.reference_frame
        self.train_or_eval_mode = config.train_or_eval_mode
        self.patch_size = 14
        
    
    @torch.no_grad()
    def encode(
        self, images: torch.Tensor, *, cache: Optional[StreamVGGTKVCache] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Encode a whole clip or append its frames to a request's geometry cache."""
        self.streamvggt.eval()
        images = self._apply_reference_frame_transform(images)
        autocast = nullcontext()
        if images.is_cuda:
            dtype = torch.bfloat16 if torch.cuda.get_device_capability(images.device)[0] >= 8 else torch.float16
            autocast = torch.amp.autocast("cuda", dtype=dtype)

        with autocast:
            if cache is None:
                layers, patch_start_idx = self.streamvggt.aggregator(images[None])
                tokens = layers[-2][0]
            else:
                tokens, patch_start_idx = self._encode_cached(images, cache)

            features = tokens[:, patch_start_idx:]
            concat_features = torch.cat([tokens[:, :1], features], dim=1)

        return self._apply_inverse_reference_frame_transform(features), concat_features

    def _encode_cached(
        self, images: torch.Tensor, cache: StreamVGGTKVCache
    ) -> Tuple[torch.Tensor, int]:
        if self.training or self.reference_frame != "first":
            raise ValueError("StreamVGGT KV caching requires eval mode and reference_frame='first'.")
        if images.ndim != 4 or images.shape[0] == 0:
            raise ValueError("Expected a non-empty sequence of frames [T, C, H, W].")

        aggregator = self.streamvggt.aggregator
        frame_size = tuple(images.shape[-2:])
        if cache.past_key_values is None:
            cache.past_key_values = [None] * aggregator.depth
            cache.frame_size = frame_size
        elif cache.frame_size != frame_size:
            raise ValueError(f"StreamVGGT frame size changed from {cache.frame_size} to {frame_size}.")

        # The cached aggregator accepts exactly one frame per call, including prefill.
        # Keep only the layer used by VSFI while accumulating history for every layer.
        tokens = []
        for frame in images:
            layers, patch_start_idx, cache.past_key_values = aggregator(
                frame[None, None],
                past_key_values=cache.past_key_values,
                use_cache=True,
                past_frame_idx=cache.num_frames,
            )
            cache.num_frames += 1
            tokens.append(layers[-2][0])
            del layers

        return torch.cat(tokens, dim=0), patch_start_idx
    
    def get_feature_dim(self) -> int:
        """Get StreamVGGT feature dimension."""
        return 2048  # StreamVGGT feature dimension

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """Forward pass for compatibility."""
        return self.encode(images)
    
    def _apply_reference_frame_transform(self, images: torch.Tensor) -> torch.Tensor:
        """Apply reference frame transformation if needed."""
        if self.reference_frame != "first":
            return torch.flip(images, dims=(0,))
        return images
    
    def _apply_inverse_reference_frame_transform(self, features: torch.Tensor) -> torch.Tensor:
        """Apply inverse reference frame transformation if needed."""
        if self.reference_frame != "first":
            return torch.flip(features, dims=(0,))
        return features

    
    def load_model(self, model_path: str) -> None:
        """Load pretrained StreamVGGT model."""
        from ..streamvggt.models.streamvggt import StreamVGGT
        self.streamvggt = StreamVGGT.from_pretrained(model_path, enable_camera=True, enable_point=True, enable_depth=True, enable_track=False)

        # Freeze parameters if required
        if self.freeze_encoder:
            for param in self.streamvggt.parameters():
                param.requires_grad = False
