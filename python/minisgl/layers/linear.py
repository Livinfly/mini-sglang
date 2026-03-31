# =============================================================================
# linear.py - Tensor-Parallel Linear Layers for MiniSGLang
# =============================================================================
# This file implements various linear layers with tensor parallelism (TP) support.
# Key components:
#   - _LinearTPImpl: Base implementation for TP-aware linear layers
#   - LinearQKVMerged: Splits Q, K, V projection heads across TP ranks
#   - LinearColParallelMerged: General column-parallel linear layer
#   - LinearOProj: Output projection with all_reduce for attention output
#   - LinearRowParallel: Row-parallel linear layer with all_reduce
#
# Tensor Parallelism Strategy:
#   - Column-parallel layers split output dimension across TP ranks
#   - Row-parallel layers split input dimension across TP ranks
#   - Communication via DistributedCommunicator for all_reduce operations
#   - Depends on minisgl.distributed for TP info and communication
# =============================================================================

from __future__ import annotations

from typing import List

import torch
import torch.nn.functional as F
from minisgl.distributed import DistributedCommunicator, get_tp_info
from minisgl.utils import divide_even

from .base import BaseOP


# =============================================================================
# _LinearTPImpl - Base Implementation for TP-Aware Linear Layers
# =============================================================================
# This internal class provides the core linear layer implementation with
# tensor parallelism awareness. It stores both full and local dimensions
# to support distributed parameter loading and TP-specific operations.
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
# LinearColParallelMerged - Column-Parallel Linear Layer
# =============================================================================
# Column-parallel linear layer that splits the output dimension across TP ranks.
# Each TP rank computes a portion of the output, enabling parallel computation.
# Used for projection layers where output can be split (e.g., QKV projections).
#
# Tensor Parallelism Strategy:
#   - Output dimension split evenly across TP ranks
#   - Each rank computes local_output_size = full_output_size / tp_size
#   - No communication needed after forward pass (outputs are independent)
# =============================================================================


class LinearColParallelMerged(_LinearTPImpl):
    def __init__(
        self,
        input_size: int,
        output_sizes: List[int],
        has_bias: bool,
    ):
        # check that all output sizes are divisible by tp_size
        tp_info = get_tp_info()
        tp_output_sizes = [divide_even(size, tp_info.size) for size in output_sizes]
        output_size = sum(output_sizes)
        tp_output_size = sum(tp_output_sizes)
        super().__init__(input_size, output_size, input_size, tp_output_size, has_bias)


# =============================================================================
# LinearQKVMerged - QKV Projection Layer with Head Splitting
# =============================================================================
# Specialized linear layer for QKV (Query, Key, Value) projections in attention.
# Splits Q, K, V heads across TP ranks for GQA (Grouped Query Attention).
#
# Tensor Parallelism Strategy:
#   - Q heads split across TP ranks (num_qo_heads / tp_size)
#   - K, V heads split across TP ranks (num_kv_heads / tp_size)
#   - GQA ratio maintained: each TP rank gets proportional Q and KV heads
#   - Output dimension = (GQA_ratio + 2) * local_kv_heads * head_dim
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
# LinearOProj - Output Projection with all_reduce
# =============================================================================
# Output projection layer for attention that combines partial outputs from
# all TP ranks using all_reduce operation.
#
# Tensor Parallelism Strategy:
#   - Input dimension split across TP ranks (each rank gets local_input_size)
#   - Each rank computes partial output: y = W_local @ x_local
#   - all_reduce operation sums partial outputs across all ranks
#   - Final output has full_output_size dimension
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
# LinearRowParallel - Row-Parallel Linear Layer with all_reduce
# =============================================================================
# Row-parallel linear layer that splits the input dimension across TP ranks.
# Each TP rank computes a partial result, then all_reduce combines them.
#
# Tensor Parallelism Strategy:
#   - Input dimension split across TP ranks (each rank gets local_input_size)
#   - Each rank computes partial output: y_local = W_full @ x_local
#   - all_reduce operation sums partial outputs across all ranks
#   - Final output has full_output_size dimension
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
