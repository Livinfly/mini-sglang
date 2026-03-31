# =============================================================================
# activation.py - Fused Activation Functions for MiniSGLang
# =============================================================================
# This file implements fused activation functions for efficient transformer
# computation.
#
# Key components:
#   - silu_and_mul(): Fused SiLU activation with gating (SwiGLU pattern)
#
# Tensor Parallelism Strategy:
#   - Activation functions are applied locally on each TP rank
#   - No communication needed (element-wise operations)
#   - Input tensor split along last dimension: [x1, x2] -> SiLU(x1) * x2
# =============================================================================

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch


# =============================================================================
# silu_and_mul - Fused SiLU Activation with Gating (SwiGLU)
# =============================================================================
# Implements the SwiGLU activation pattern used in modern LLMs:
#   output = SiLU(x1) * x2, where x = [x1, x2] split along last dimension
#
# SiLU (Sigmoid Linear Unit) formula: SiLU(x) = x * sigmoid(x)
# SwiGLU combines SiLU activation with element-wise gating for better
# expressiveness and gradient flow.
#
# Implementation uses flashinfer.silu_and_mul for single-kernel fusion.
# =============================================================================


def silu_and_mul(x: torch.Tensor) -> torch.Tensor:
    from flashinfer import silu_and_mul

    return silu_and_mul(x)


__all__ = ["silu_and_mul"]
