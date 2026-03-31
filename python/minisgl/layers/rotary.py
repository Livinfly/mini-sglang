# =============================================================================
# rotary.py - MiniSGLang 的旋转位置嵌入 (RoPE)
# =============================================================================
# 本文件实现了旋转位置嵌入 (RoPE)，一种在现代 LLM（如 LLaMA、Mistral 等）中
# 使用的流行位置编码方法。
#
# 关键组件：
#   - RotaryEmbedding: 使用 flashinfer 的核心 RoPE 实现
#   - get_rope(): 带有 LRU 缓存的工厂函数，用于高效重用
#   - 支持 LLaMA3 风格的 rope scaling（频率调整）
#
# 张量并行策略：
#   - RoPE 在每个 TP rank 上本地应用（无需通信）
#   - 位置嵌入按头部独立计算
#   - 参数（cos/sin 缓存）在所有 ranks 上复制
# =============================================================================

from __future__ import annotations

import math
from functools import lru_cache
from typing import Any, Callable, Dict, Tuple

import torch

from .base import StateLessOP


# =============================================================================
# RotaryEmbedding - 核心 RoPE 实现
# =============================================================================
# 使用预计算的 cos/sin 缓存实现旋转位置嵌入。
# RoPE 通过位置相关角度旋转查询和键向量。
#
# 关键特性：
#   - 预计算所有位置（最多 max_position）的 cos/sin 缓存
#   - 使用 flashinfer.apply_rope_with_cos_sin_cache_inplace 提高效率
#   - 支持可选的后处理以进行 rope scaling（例如 LLaMA3）
#   - 有效的头部大小：64、128、256、512（flashinfer 要求）
# =============================================================================


class RotaryEmbedding(StateLessOP):
    def __init__(
        self,
        head_size: int,
        rotary_dim: int,
        max_position_embeddings: int,
        base: float,
        post_process: None | Callable[[torch.Tensor], torch.Tensor] = None,
    ) -> None:
        super().__init__()
        self.head_size = head_size
        assert rotary_dim == head_size
        inv_freq = 1.0 / (base ** (torch.arange(0, rotary_dim, 2, dtype=torch.float) / rotary_dim))
        if post_process is not None:
            inv_freq = post_process(inv_freq)
        t = torch.arange(max_position_embeddings, dtype=torch.float)
        freqs = torch.einsum("i,j -> ij", t, inv_freq)
        cos = freqs.cos()
        sin = freqs.sin()
        # 缓冲区，因此不加载/保存
        self._cos_sin_cache = torch.cat((cos, sin), dim=-1)
        assert self.head_size in [64, 128, 256, 512]

        from flashinfer import apply_rope_with_cos_sin_cache_inplace

        self.apply_rope_with_cos_sin_cache_inplace = apply_rope_with_cos_sin_cache_inplace

    def forward(
        self,
        positions: torch.Tensor,
        query: torch.Tensor,
        key: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        self.apply_rope_with_cos_sin_cache_inplace(
            positions=positions,
            query=query,
            key=key,
            head_size=self.head_size,
            cos_sin_cache=self._cos_sin_cache,
        )
        return query, key


# =============================================================================
# _get_rope - 带缩放支持的内部工厂函数
# =============================================================================
# 创建具有可选 rope scaling 的 RotaryEmbedding 的内部函数。
# 支持 LLaMA3 风格的缩放，基于波长进行频率调整。
#
# LLaMA3 的缩放策略：
#   - 高频：保持不变（波长 < original_max/high_freq_factor）
#   - 低频：缩小（波长 > original_max/low_freq_factor）
#   - 中频：在高频和低频之间平滑插值
# =============================================================================


def _get_rope(
    head_dim: int,
    rotary_dim: int,
    max_position: int,
    base: float,
    rope_scaling: Dict[str, Any] | None = None,
) -> RotaryEmbedding:
    if rope_scaling is None:
        return RotaryEmbedding(head_dim, rotary_dim, max_position, base)
    # 需要测试一些情况：
    match rope_scaling["rope_type"]:
        case "llama3":
            scaling_factor: float = rope_scaling["factor"]
            low_freq_factor: float = rope_scaling["low_freq_factor"]
            high_freq_factor: float = rope_scaling["high_freq_factor"]
            original_max_position: int = rope_scaling["original_max_position_embeddings"]

            def post_process(inv_freq: torch.Tensor) -> torch.Tensor:
                # 如果 low_freq_factor == high_freq_factor 则不平滑
                wave_len = 2 * math.pi / inv_freq
                if low_freq_factor == high_freq_factor:
                    return torch.where(
                        wave_len < original_max_position / high_freq_factor,
                        inv_freq,
                        inv_freq / scaling_factor,
                    )

                delta = high_freq_factor - low_freq_factor
                smooth = (original_max_position / wave_len - low_freq_factor) / delta
                smooth = torch.clamp(smooth, 0, 1)
                factor = (1 - smooth) / scaling_factor + smooth
                return factor * inv_freq

            return RotaryEmbedding(head_dim, rotary_dim, max_position, base, post_process)

    raise ValueError(f"Unsupported {rope_scaling = }")


_ROPE_DEVICE: torch.device | None = None


# =============================================================================
# set_rope_device - 设置 RoPE 初始化的设备
# =============================================================================
# 当使用 meta 设备进行模型初始化时，无法在 meta 上创建 RoPE。
# 此函数设置用于 RoPE 创建的目标设备。
# =============================================================================


def set_rope_device(device: torch.device):
    global _ROPE_DEVICE
    _ROPE_DEVICE = device


# =============================================================================
# get_rope - RoPE 的缓存工厂函数
# =============================================================================
# 创建并缓存 RotaryEmbedding 实例的公共工厂函数。
# LRU 缓存确保相同配置重用相同的 RoPE 对象（内存高效）。
#
# 特性：
#   - 按配置缓存 RoPE (head_dim, rotary_dim, max_position, base)
#   - 通过使用 set_rope_device() 的显式设备处理 meta 设备
#   - 将 rope_scaling 元组转换为字典以供内部使用
# =============================================================================


@lru_cache()
def get_rope(
    head_dim: int,
    rotary_dim: int,
    max_position: int,
    base: float,
    rope_scaling: Tuple[Tuple[str, Any], ...] | None = None,
) -> RotaryEmbedding:
    rope_map = dict(rope_scaling) if rope_scaling is not None else None
    t = torch.tensor([])
    if t.device == torch.device("meta"):
        # 我们不能将 meta 设备用于 rope
        if _ROPE_DEVICE is None:
            raise RuntimeError(
                "We cannot use meta device for rope. Please call set_rope_device() first."
            )
        with torch.device(_ROPE_DEVICE):
            return _get_rope(head_dim, rotary_dim, max_position, base, rope_map)
    return _get_rope(head_dim, rotary_dim, max_position, base, rope_map)


__all__ = ["get_rope", "RotaryEmbedding", "set_rope_device"]
