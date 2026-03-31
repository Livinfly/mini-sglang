# =============================================================================
# Base LLM Model Interface
# =============================================================================
# This module defines the abstract base class for all language models.
# Key responsibilities:
#   - BaseLLMModel: Abstract base class that all models must implement
#   - Uses @register decorator for model factory pattern
#   - forward() interface: Takes no arguments, reads from global context
#   - load_weights() interface: Loads model weights from HuggingFace format
# =============================================================================

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

from minisgl.layers import BaseOP

if TYPE_CHECKING:
    import torch


# =============================================================================
# Abstract Base Class
# =============================================================================
class BaseLLMModel(ABC, BaseOP):
    @abstractmethod
    def forward(self) -> torch.Tensor: ...
