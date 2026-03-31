# =============================================================================
# Model Factory and Registry
# =============================================================================
# This module serves as the model factory for the mini-sglang library.
# It provides:
# - create_model(): A factory function that instantiates the appropriate model
#   class based on the model path/name (e.g., "llama", "qwen3").
# - Re-exports key classes: BaseLLMModel, ModelConfig, RotaryConfig, and
#   load_hf_weight for convenient access.
# =============================================================================

from __future__ import annotations

from .base import BaseLLMModel
from .config import ModelConfig, RotaryConfig
from .weight import load_hf_weight


# -----------------------------------------------------------------------------
# Model Factory Function
# -----------------------------------------------------------------------------
# Creates the correct model class instance by inspecting the model path.
# Supported models: "llama" -> LlamaForCausalLM, "qwen3" -> Qwen3ForCausalLM.
# Uses lazy imports to avoid loading unused model code.
# -----------------------------------------------------------------------------
def create_model(model_path: str, model_config: ModelConfig) -> BaseLLMModel:
    model_name = model_path.lower()
    if "llama" in model_name:
        from .llama import LlamaForCausalLM

        return LlamaForCausalLM(model_config)
    elif "qwen3" in model_name:
        from .qwen3 import Qwen3ForCausalLM

        return Qwen3ForCausalLM(model_config)
    else:
        raise ValueError(f"Unsupported model: {model_path}")


__all__ = ["BaseLLMModel", "load_hf_weight", "create_model", "ModelConfig", "RotaryConfig"]
