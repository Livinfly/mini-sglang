# =============================================================================
# 基础 LLM 模型接口
# =============================================================================
# 本模块定义了所有语言模型的抽象基类。
# 关键职责：
#   - BaseLLMModel: 所有模型必须实现的抽象基类
#   - 使用 @register 装饰器实现模型工厂模式
#   - forward() 接口：不接受参数，从全局上下文读取
#   - load_weights() 接口：从 HuggingFace 格式加载模型权重
# =============================================================================

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

from minisgl.layers import BaseOP

if TYPE_CHECKING:
    import torch


# =============================================================================
# 抽象基类
# =============================================================================
class BaseLLMModel(ABC, BaseOP):
    @abstractmethod
    def forward(self) -> torch.Tensor: ...
