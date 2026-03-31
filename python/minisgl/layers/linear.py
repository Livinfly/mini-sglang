# =============================================================================
# linear.py - MiniSGLang 的张量并行线性层
# =============================================================================
# 本文件实现了具有张量并行 (TP) 支持的各种线性层。
# 关键组件：
#   - _LinearTPImpl: TP 感知线性层的基础实现
#   - LinearQKVMerged: 跨 TP ranks 拆分 Q、K、V 投影头
#   - LinearColParallelMerged: 通用列并行线性层
#   - LinearOProj: 用于注意力输出的带 all_reduce 的输出投影
#   - LinearRowParallel: 带 all_reduce 的行并行线性层
#
# 张量并行策略：
#   - 列并行层跨 TP ranks 拆分输出维度
#   - 行并行层跨 TP ranks 拆分输入维度
#   - 通过 DistributedCommunicator 进行 all_reduce 操作通信
#   - 依赖 minisgl.distributed 获取 TP 信息和通信
# =============================================================================

from __future__ import annotations

from typing import List

import torch
import torch.nn.functional as F
from minisgl.distributed import DistributedCommunicator, get_tp_info
from minisgl.utils import divide_even

from .base import BaseOP


# =============================================================================
# _LinearTPImpl - TP 感知线性层的基础实现
# =============================================================================
# 这个内部类提供了具有张量并行感知的核心线性层实现。
# 它存储完整维度和本地维度，以支持分布式参数加载和特定于 TP 的操作。
# =============================================================================


class _LinearTPImpl(BaseOP):
    """Real implementation of a linear layer with tensor parallelism."""

    def __init__(
        self,
        full_isize: int,
        full_osize: int,
        local_isize: int,
        local_osize: int,
        has_bias: bool,
    ):
        self.full_input_size = full_isize
        self.full_output_size = full_osize
        self.local_input_size = local_isize
        self.local_output_size = local_osize
        self.weight = torch.empty(local_osize, local_isize)
        self.bias = torch.empty(local_osize) if has_bias else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.weight, self.bias)


# =============================================================================
# LinearColParallelMerged - 列并行线性层
# =============================================================================
# 列并行线性层，跨 TP ranks 拆分输出维度。
# 每个 TP rank 计算输出的一部分，实现并行计算。
# 用于输出可拆分的投影层（例如 QKV 投影）。
#
# 张量并行策略：
#   - 输出维度均匀拆分到 TP ranks
#   - 每个 rank 计算 local_output_size = full_output_size / tp_size
#   - 前向传播后无需通信（输出是独立的）
# =============================================================================


class LinearColParallelMerged(_LinearTPImpl):
    def __init__(
        self,
        input_size: int,
        output_sizes: List[int],
        has_bias: bool,
    ):
        # 检查所有输出大小是否可被 tp_size 整除
        tp_info = get_tp_info()
        tp_output_sizes = [divide_even(size, tp_info.size) for size in output_sizes]
        output_size = sum(output_sizes)
        tp_output_size = sum(tp_output_sizes)
        super().__init__(input_size, output_size, input_size, tp_output_size, has_bias)


# =============================================================================
# LinearQKVMerged - 带头拆分的 QKV 投影层
# =============================================================================
# 用于注意力中 QKV（Query、Key、Value）投影的专用线性层。
# 跨 TP ranks 拆分 Q、K、V 头，用于 GQA（分组查询注意力）。
#
# 张量并行策略：
#   - Q 头跨 TP ranks 拆分 (num_qo_heads / tp_size)
#   - K、V 头跨 TP ranks 拆分 (num_kv_heads / tp_size)
#   - 保持 GQA 比率：每个 TP rank 获得成比例的 Q 和 KV 头
#   - 输出维度 = (GQA_ratio + 2) * local_kv_heads * head_dim
# =============================================================================


class LinearQKVMerged(_LinearTPImpl):
    def __init__(
        self,
        hidden_size: int,
        head_dim: int,
        num_qo_heads: int,
        num_kv_heads: int,
        has_bias: bool,
    ):
        tp_info = get_tp_info()

        GQA_ratio = divide_even(num_qo_heads, num_kv_heads)
        local_num_kv = divide_even(num_kv_heads, tp_info.size)
        full_isize = hidden_size
        full_osize = (GQA_ratio + 2) * num_kv_heads * head_dim
        local_isize = hidden_size
        local_osize = (GQA_ratio + 2) * local_num_kv * head_dim
        super().__init__(full_isize, full_osize, local_isize, local_osize, has_bias)


# =============================================================================
# LinearOProj - 带 all_reduce 的输出投影
# =============================================================================
# 注意力的输出投影层，使用 all_reduce 操作组合来自所有 TP ranks 的部分输出。
#
# 张量并行策略：
#   - 输入维度跨 TP ranks 拆分（每个 rank 获得 local_input_size）
#   - 每个 rank 计算部分输出：y = W_local @ x_local
#   - all_reduce 操作对所有 rank 的部分输出求和
#   - 最终输出具有 full_output_size 维度
# =============================================================================


class LinearOProj(_LinearTPImpl):
    def __init__(self, input_size: int, output_size: int, has_bias: bool):
        tp_info = get_tp_info()
        full_isize = input_size
        full_osize = output_size
        local_isize = divide_even(input_size, tp_info.size)
        local_osize = output_size
        self._comm = DistributedCommunicator()
        self._tp_size = tp_info.size
        super().__init__(full_isize, full_osize, local_isize, local_osize, has_bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = F.linear(x, self.weight, self.bias)
        if self._tp_size > 1:
            y = self._comm.all_reduce(y)
        return y


# =============================================================================
# LinearRowParallel - 带 all_reduce 的行并行线性层
# =============================================================================
# 行并行线性层，跨 TP ranks 拆分输入维度。
# 每个 TP rank 计算部分结果，然后 all_reduce 将它们组合。
#
# 张量并行策略：
#   - 输入维度跨 TP ranks 拆分（每个 rank 获得 local_input_size）
#   - 每个 rank 计算部分输出：y_local = W_full @ x_local
#   - all_reduce 操作对所有 rank 的部分输出求和
#   - 最终输出具有 full_output_size 维度
# =============================================================================


class LinearRowParallel(_LinearTPImpl):
    def __init__(
        self,
        input_size: int,
        output_size: int,
        has_bias: bool,
    ):
        tp_info = get_tp_info()
        local_input_size = divide_even(input_size, tp_info.size)
        local_output_size = output_size
        self._comm = DistributedCommunicator()
        self._tp_size = tp_info.size
        super().__init__(input_size, output_size, local_input_size, local_output_size, has_bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = F.linear(x, self.weight, self.bias)
        if self._tp_size > 1:
            y = self._comm.all_reduce(y)
        return y
