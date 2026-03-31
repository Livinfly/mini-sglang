# =============================================================================
# rotary.py - Rotary Position Embedding (RoPE) for MiniSGLang
# =============================================================================
# This file implements Rotary Position Embedding (RoPE), a popular position
# encoding method used in modern LLMs like LLaMA, Mistral, etc.
#
# Key components:
#   - RotaryEmbedding: Core RoPE implementation using flashinfer
#   - get_rope(): Factory function with LRU caching for efficient reuse
#   - Support for LLaMA3-style rope scaling (frequency adjustment)
#
# Tensor Parallelism Strategy:
#   - RoPE is applied locally on each TP rank (no communication needed)
#   - Position embeddings computed independently per head
#   - Parameters (cos/sin cache) replicated across all ranks
# =============================================================================

from __future__ import annotations

import math
from functools import lru_cache
from typing import Any, Callable, Dict, Tuple

import torch

from .base import StateLessOP


# =============================================================================
# RotaryEmbedding - Core RoPE Implementation
# =============================================================================
# Implements Rotary Position Embedding using precomputed cos/sin cache.
# RoPE rotates query and key vectors by position-dependent angles.
#
# Key features:
#   - Precomputes cos/sin cache for all positions up to max_position
#   - Uses flashinfer.apply_rope_with_cos_sin_cache_inplace for efficiency
#   - Supports optional post-processing for rope scaling (e.g., LLaMA3)
#   - Valid head sizes: 64, 128, 256, 512 (flashinfer requirement)
# =============================================================================


class RotaryEmbedding(StateLessOP):
    def __init__(
        self,
        head_size: int,
        rotary_dim: int,
        max_position_embeddings: int,
        base: float,
        post_process: None | Callable[[torch.Tensor], torch.Tensor] = None,
    ) -> None:
        super().__init__()
        self.head_size = head_size
        assert rotary_dim == head_size
        inv_freq = 1.0 / (base ** (torch.arange(0, rotary_dim, 2, dtype=torch.float) / rotary_dim))
        if post_process is not None:
            inv_freq = post_process(inv_freq)
        t = torch.arange(max_position_embeddings, dtype=torch.float)
        freqs = torch.einsum("i,j -> ij", t, inv_freq)
        cos = freqs.cos()
        sin = freqs.sin()
        # buffer, so don't load/save
        self._cos_sin_cache = torch.cat((cos, sin), dim=-1)
        assert self.head_size in [64, 128, 256, 512]

        from flashinfer import apply_rope_with_cos_sin_cache_inplace

        self.apply_rope_with_cos_sin_cache_inplace = apply_rope_with_cos_sin_cache_inplace

    def forward(
        self,
        positions: torch.Tensor,
        query: torch.Tensor,
        key: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        self.apply_rope_with_cos_sin_cache_inplace(
            positions=positions,
            query=query,
            key=key,
            head_size=self.head_size,
            cos_sin_cache=self._cos_sin_cache,
        )
        return query, key


# =============================================================================
# _get_rope - Internal Factory with Scaling Support
# =============================================================================
# Internal function that creates RotaryEmbedding with optional rope scaling.
# Supports LLaMA3-style scaling with frequency adjustment based on wavelength.
#
# Scaling strategy for LLaMA3:
#   - High frequency: kept as-is (wavelength < original_max/high_freq_factor)
#   - Low frequency: scaled down (wavelength > original_max/low_freq_factor)
#   - Middle frequency: smooth interpolation between high and low
# =============================================================================


def _get_rope(
    head_dim: int,
    rotary_dim: int,
    max_position: int,
    base: float,
    rope_scaling: Dict[str, Any] | None = None,
) -> RotaryEmbedding:
    if rope_scaling is None:
        return RotaryEmbedding(head_dim, rotary_dim, max_position, base)
    # need to test some cases:
    match rope_scaling["rope_type"]:
        case "llama3":
            scaling_factor: float = rope_scaling["factor"]
            low_freq_factor: float = rope_scaling["low_freq_factor"]
            high_freq_factor: float = rope_scaling["high_freq_factor"]
            original_max_position: int = rope_scaling["original_max_position_embeddings"]

            def post_process(inv_freq: torch.Tensor) -> torch.Tensor:
                # no smooth if low_freq_factor == high_freq_factor
                wave_len = 2 * math.pi / inv_freq
                if low_freq_factor == high_freq_factor:
                    return torch.where(
                        wave_len < original_max_position / high_freq_factor,
                        inv_freq,
                        inv_freq / scaling_factor,
                    )

                delta = high_freq_factor - low_freq_factor
                smooth = (original_max_position / wave_len - low_freq_factor) / delta
                smooth = torch.clamp(smooth, 0, 1)
                factor = (1 - smooth) / scaling_factor + smooth
                return factor * inv_freq

            return RotaryEmbedding(head_dim, rotary_dim, max_position, base, post_process)

    raise ValueError(f"Unsupported {rope_scaling = }")


_ROPE_DEVICE: torch.device | None = None


# =============================================================================
# set_rope_device - Set Device for RoPE Initialization
# =============================================================================
# When using meta device for model initialization, RoPE cannot be created on meta.
# This function sets the target device for RoPE creation.
# =============================================================================


def set_rope_device(device: torch.device):
    global _ROPE_DEVICE
    _ROPE_DEVICE = device


# =============================================================================
# get_rope - Cached Factory Function for RoPE
# =============================================================================
# Public factory function that creates and caches RotaryEmbedding instances.
# LRU cache ensures same configuration reuses same RoPE object (memory efficient).
#
# Features:
#   - Caches RoPE by configuration (head_dim, rotary_dim, max_position, base)
#   - Handles meta device by using explicit device from set_rope_device()
#   - Converts rope_scaling tuple to dict for internal use
# =============================================================================


@lru_cache()
def get_rope(
    head_dim: int,
    rotary_dim: int,
    max_position: int,
    base: float,
    rope_scaling: Tuple[Tuple[str, Any], ...] | None = None,
) -> RotaryEmbedding:
    rope_map = dict(rope_scaling) if rope_scaling is not None else None
    t = torch.tensor([])
    if t.device == torch.device("meta"):
        # we cannot use meta device for rope
        if _ROPE_DEVICE is None:
            raise RuntimeError(
                "We cannot use meta device for rope. Please call set_rope_device() first."
            )
        with torch.device(_ROPE_DEVICE):
            return _get_rope(head_dim, rotary_dim, max_position, base, rope_map)
    return _get_rope(head_dim, rotary_dim, max_position, base, rope_map)


__all__ = ["get_rope", "RotaryEmbedding", "set_rope_device"]
