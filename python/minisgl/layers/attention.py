# =============================================================================
# attention.py - MiniSGLang 的多头注意力层
# =============================================================================
# 本文件实现了完整的多头注意力层，结合了：
#   - QKV 投影（从组合张量中分割 Q、K、V）
#   - 可选的 Q/K 归一化（用于 QK-Norm 变体）
#   - 旋转位置嵌入 (RoPE)
#   - 通过 flashinfer 后端进行注意力计算
#   - 输出重塑
#
# 张量并行策略：
#   - QKV 头跨 TP ranks 拆分（num_qo_heads 和 num_kv_heads 除以 tp_size）
#   - 每个 rank 上使用本地头进行注意力计算
#   - 注意力层内部无需通信（由 LinearOProj 处理）
# =============================================================================

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from minisgl.core import get_global_ctx
from minisgl.distributed import get_tp_info
from minisgl.utils import divide_even

from .base import StateLessOP
from .rotary import get_rope

if TYPE_CHECKING:
    from minisgl.layers import RMSNorm
    from minisgl.models import RotaryConfig


# =============================================================================
# AttentionLayer - 完整的多头注意力实现
# =============================================================================
# 本层实现完整的多头注意力机制：
#   1. 将组合的 QKV 张量分割为单独的 Q、K、V 张量
#   2. 应用可选的 Q/K 归一化（QK-Norm）
#   3. 应用旋转位置嵌入 (RoPE)
#   4. 通过 flashinfer 后端计算注意力
#   5. 为下游层重塑输出
#
# 使用 ctx.batch 获取注意力元数据（位置、KV cache 等）
# =============================================================================


class AttentionLayer(StateLessOP):
    def __init__(
        self,
        layer_id: int,
        num_qo_heads: int,
        num_kv_heads: int,
        head_dim: int,
        rotary_config: RotaryConfig,
        q_norm: RMSNorm | None = None,
        k_norm: RMSNorm | None = None,
    ):
        assert num_qo_heads % num_kv_heads == 0
        self.layer_id = layer_id
        self.head_dim = head_dim
        tp_size = get_tp_info().size
        self.num_qo_heads = divide_even(num_qo_heads, tp_size)
        self.num_kv_heads = divide_even(num_kv_heads, tp_size)
        self.qo_attn_dim = self.num_qo_heads * head_dim
        self.kv_attn_dim = self.num_kv_heads * head_dim
        self.rotary = get_rope(
            head_dim=head_dim,
            rotary_dim=rotary_config.rotary_dim,
            max_position=rotary_config.max_position,
            base=rotary_config.base,
            rope_scaling=tuple(rotary_config.scaling.items()) if rotary_config.scaling else None,
        )
        self.q_norm = q_norm
        self.k_norm = k_norm

    def forward(self, qkv: torch.Tensor) -> torch.Tensor:
        ctx = get_global_ctx()
        metadata = ctx.batch.attn_metadata
        q, k, v = qkv.split([self.qo_attn_dim, self.kv_attn_dim, self.kv_attn_dim], dim=-1)
        if self.q_norm is not None:
            self.q_norm.forward_inplace(q.view(-1, self.num_qo_heads, self.head_dim))
        if self.k_norm is not None:
            self.k_norm.forward_inplace(k.view(-1, self.num_kv_heads, self.head_dim))
        if self.rotary:
            q, k = self.rotary.forward(metadata.positions, q, k)
        q = q.view(-1, self.num_qo_heads, self.head_dim)
        o = ctx.attn_backend.forward(q, k, v, self.layer_id, ctx.batch)
        return o.view(-1, self.qo_attn_dim)
