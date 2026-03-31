# =============================================================================
# norm.py - MiniSGLang 的归一化层
# =============================================================================
# 本文件实现了归一化层，主要是 RMSNorm（均方根归一化）及其融合变体。
#
# 关键组件：
#   - RMSNorm: 使用 flashinfer 的标准 RMSNorm 实现
#   - RMSNormFused: 融合版本，将残差加法与归一化结合
#
# 张量并行策略：
#   - 归一化层在每个 TP rank 上本地应用
#   - 无需通信（归一化是逐元素操作）
#   - 参数（权重）在所有 TP ranks 上复制
# =============================================================================

from typing import Tuple

import torch

from .base import BaseOP


# =============================================================================
# RMSNorm - 均方根归一化
# =============================================================================
# RMSNorm 通过均方根对激活进行归一化，不进行中心化。
# 公式：y = x / RMS(x) * weight，其中 RMS(x) = sqrt(mean(x^2) + eps)
#
# 相对于 LayerNorm 的优势：
#   - 计算效率更高（无需均值中心化）
#   - 更好的数值稳定性
#   - 用于现代 LLM，如 LLaMA、Mistral 等。
#
# 实现使用 flashinfer.rmsnorm 进行 GPU 优化计算。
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
# RMSNormFused - 带残差加法的融合 RMSNorm
# =============================================================================
# 此变体将残差加法与 RMSNorm 融合以获得更好的性能。
# 用于在归一化之前应用残差连接的 transformer 块。
#
# 操作：如果 residual 为 None: y = RMSNorm(x)
#        否则: x = x + residual; y = RMSNorm(x)
#
# 使用 flashinfer.fused_add_rmsnorm 进行单核执行。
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
