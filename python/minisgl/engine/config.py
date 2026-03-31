# =============================================================================
# 引擎配置模块
# =============================================================================
# 本模块定义了引擎配置 dataclass，它在模型配置的基础上扩展了引擎专用设置。
# 关键职责：
#   - EngineConfig: 推理引擎的主配置
#   - 包含设置项：模型路径、dtype、TP 信息、CUDA graph 批次大小、
#     内存比例、页大小、分布式超时等
#   - 提供 HF config 和 ModelConfig 的缓存属性
#   - 计算派生属性如 max_seq_len 和分布式地址
# =============================================================================

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from typing import TYPE_CHECKING, List

import torch
from minisgl.distributed import DistributedInfo
from minisgl.utils import cached_load_hf_config

if TYPE_CHECKING:
    from minisgl.models import ModelConfig


# =============================================================================
# 引擎配置 Dataclass
# =============================================================================
@dataclass(frozen=True)
class EngineConfig:
    model_path: str
    tp_info: DistributedInfo
    dtype: torch.dtype
    max_running_req: int = 256
    attention_backend: str = "auto"
    cuda_graph_bs: List[int] | None = None
    cuda_graph_max_bs: int | None = None
    page_size: int = 1
    memory_ratio: float = 0.9
    distributed_timeout: float = 60.0
    use_dummy_weight: bool = False
    use_pynccl: bool = True
    max_seq_len_override: int | None = None
    num_page_override: int | None = None  # 如果不为 None，将覆盖页数

    # =========================================================================
    # 缓存属性 - 从 HuggingFace 模型延迟加载
    # =========================================================================
    @cached_property
    def hf_config(self):
        return cached_load_hf_config(self.model_path)

    @cached_property
    def model_config(self) -> ModelConfig:
        from minisgl.models import ModelConfig

        return ModelConfig.from_hf(self.hf_config)

    # =========================================================================
    # 计算属性 - 从模型配置派生
    # =========================================================================
    @property
    def max_seq_len(self) -> int:
        if self.max_seq_len_override is not None:
            return self.max_seq_len_override
        return self.model_config.rotary_config.max_position

    @property
    def max_forward_len(self) -> int:
        return self.max_seq_len

    @property
    def distributed_addr(self) -> str:
        return "tcp://127.0.0.1:23333"
