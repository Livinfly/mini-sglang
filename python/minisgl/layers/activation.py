# =============================================================================
# activation.py - MiniSGLang 的融合激活函数
# =============================================================================
# 本文件实现了用于高效 transformer 计算的融合激活函数。
#
# 关键组件：
#   - silu_and_mul(): 带门控的融合 SiLU 激活（SwiGLU 模式）
#
# 张量并行策略：
#   - 激活函数在每个 TP rank 上本地应用
#   - 无需通信（逐元素操作）
#   - 输入张量沿最后一个维度拆分：[x1, x2] -> SiLU(x1) * x2
# =============================================================================

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch


# =============================================================================
# silu_and_mul - 带门控的融合 SiLU 激活 (SwiGLU)
# =============================================================================
# 实现现代 LLM 中使用的 SwiGLU 激活模式：
#   output = SiLU(x1) * x2，其中 x = [x1, x2] 沿最后一个维度拆分
#
# SiLU（Sigmoid Linear Unit）公式：SiLU(x) = x * sigmoid(x)
# SwiGLU 结合了 SiLU 激活和逐元素门控，以获得更好的表达能力和梯度流。
#
# 实现使用 flashinfer.silu_and_mul 进行单核融合。
# =============================================================================


def silu_and_mul(x: torch.Tensor) -> torch.Tensor:
    from flashinfer import silu_and_mul

    return silu_and_mul(x)


__all__ = ["silu_and_mul"]
