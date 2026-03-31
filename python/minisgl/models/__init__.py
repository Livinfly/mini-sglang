# =============================================================================
# 模型工厂和注册表
# =============================================================================
# 本模块作为 mini-sglang 库的模型工厂。
# 它提供：
# - create_model(): 一个工厂函数，根据模型路径/名称实例化适当的模型类
#   （例如 "llama"、"qwen3"）。
# - 重新导出关键类：BaseLLMModel、ModelConfig、RotaryConfig 和 load_hf_weight，
#   以便于访问。
# =============================================================================

from __future__ import annotations

from .base import BaseLLMModel
from .config import ModelConfig, RotaryConfig
from .weight import load_hf_weight


# -----------------------------------------------------------------------------
# 模型工厂函数
# -----------------------------------------------------------------------------
# 通过检查模型路径创建正确的模型类实例。
# 支持的模型："llama" -> LlamaForCausalLM，"qwen3" -> Qwen3ForCausalLM。
# 使用延迟导入以避免加载未使用的模型代码。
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
