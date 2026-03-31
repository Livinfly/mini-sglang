# =============================================================================
# 模型配置模块
# =============================================================================
# 本模块定义了 transformer 模型的配置数据类。
# 关键职责：
#   - ModelConfig: 从 HuggingFace 配置解析，包含所有架构参数
#     (hidden_size, num_layers, num_heads 等)
#   - RotaryConfig: RoPE（旋转位置嵌入）设置，包括 head_dim、rotary_dim、
#     max_position、基础频率和缩放
#   - from_hf(): 从 HuggingFace 配置创建 ModelConfig 的工厂方法
# =============================================================================

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

from transformers import LlamaConfig


# =============================================================================
# 旋转位置嵌入配置
# =============================================================================
@dataclass(frozen=True)
class RotaryConfig:
    head_dim: int
    rotary_dim: int
    max_position: int
    base: float
    scaling: Dict[str, float] | None


# =============================================================================
# 模型架构配置
# =============================================================================
@dataclass(frozen=True)
class ModelConfig:
    num_layers: int
    num_qo_heads: int
    num_kv_heads: int
    head_dim: int
    hidden_size: int
    vocab_size: int
    intermediate_size: int
    rms_norm_eps: float
    rotary_config: RotaryConfig
    hidden_act: str
    tie_word_embeddings: bool

    # =========================================================================
    # 工厂方法
    # =========================================================================
    @classmethod
    def from_hf(cls, config: LlamaConfig) -> ModelConfig:
        num_kv_heads = getattr(config, "num_key_value_heads", config.num_attention_heads)
        head_dim = getattr(config, "head_dim", config.hidden_size // config.num_attention_heads)
        tie_word_embeddings = getattr(config, "tie_word_embeddings", False)
        return cls(
            num_layers=config.num_hidden_layers,
            num_qo_heads=config.num_attention_heads,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            hidden_size=config.hidden_size,
            vocab_size=config.vocab_size,
            intermediate_size=config.intermediate_size,
            hidden_act=config.hidden_act,
            rms_norm_eps=config.rms_norm_eps,
            tie_word_embeddings=tie_word_embeddings,
            rotary_config=RotaryConfig(
                head_dim=head_dim,
                rotary_dim=head_dim,
                max_position=config.max_position_embeddings,
                base=config.rope_theta,
                scaling=getattr(config, "rope_scaling", None),
            ),
        )
