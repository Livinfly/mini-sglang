# =============================================================================
# norm.py - Normalization Layers for MiniSGLang
# =============================================================================
# This file implements normalization layers, primarily RMSNorm (Root Mean Square
# Normalization) and its fused variant.
#
# Key components:
#   - RMSNorm: Standard RMSNorm implementation using flashinfer
#   - RMSNormFused: Fused version that combines residual addition with normalization
#
# Tensor Parallelism Strategy:
#   - Normalization layers are applied locally on each TP rank
#   - No communication needed (normalization is element-wise)
#   - Parameters (weight) are replicated across all TP ranks
# =============================================================================

from typing import Tuple

import torch

from .base import BaseOP


# =============================================================================
# RMSNorm - Root Mean Square Normalization
# =============================================================================
# RMSNorm normalizes activations by their root mean square, without centering.
# Formula: y = x / RMS(x) * weight, where RMS(x) = sqrt(mean(x^2) + eps)
#
# Advantages over LayerNorm:
#   - Computationally more efficient (no mean centering)
#   - Better numerical stability
#   - Used in modern LLMs like LLaMA, Mistral, etc.
#
# Implementation uses flashinfer.rmsnorm for GPU-optimized computation.
# =============================================================================


class RMSNorm(BaseOP):
    def __init__(self, size: int, eps: float) -> None:
        from flashinfer import rmsnorm

        self.eps = eps
        self.weight = torch.empty(size)
        self.rmsnorm = rmsnorm

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.rmsnorm(x, self.weight, self.eps)

    def forward_inplace(self, x: torch.Tensor) -> None:
        self.rmsnorm(x, self.weight, self.eps, out=x)


# =============================================================================
# RMSNormFused - Fused RMSNorm with Residual Addition
# =============================================================================
# This variant fuses the residual addition with RMSNorm for better performance.
# Used in transformer blocks where residual connections are applied before norm.
#
# Operation: if residual is None: y = RMSNorm(x)
#            else: x = x + residual; y = RMSNorm(x)
#
# Uses flashinfer.fused_add_rmsnorm for single-kernel execution.
# =============================================================================


class RMSNormFused(BaseOP):
    def __init__(self, size: int, eps: float) -> None:
        from flashinfer import fused_add_rmsnorm, rmsnorm

        self.eps = eps
        self.weight = torch.empty(size)
        self.rmsnorm = rmsnorm
        self.fused_add_rmsnorm = fused_add_rmsnorm

    def forward(
        self, x: torch.Tensor, residual: torch.Tensor | None = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if residual is None:
            return self.rmsnorm(x, self.weight, self.eps), x
        self.fused_add_rmsnorm(x, residual, self.weight, self.eps)
        return x, residual
