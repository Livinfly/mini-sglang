# 基于插件栈的分布式通信实现。
# 提供抽象 DistributedImpl 接口和具体实现：
# TorchDistributedImpl（使用 torch.distributed）和 PyNCCLDistributedImpl（使用 PyNCCL）。
# DistributedCommunicator 管理插件栈以实现灵活的通信。

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import TYPE_CHECKING, List

import torch
import torch.distributed as dist

if TYPE_CHECKING:
    from minisgl.distributed import DistributedInfo
    from minisgl.kernel import PyNCCLCommunicator


# 分布式通信实现的抽象基类。
# 定义 all_reduce 和 all_gather 接口。
@dataclass
class DistributedImpl(ABC):
    @abstractmethod
    def all_reduce(self, x: torch.Tensor) -> torch.Tensor: ...

    @abstractmethod
    def all_gather(self, x: torch.Tensor) -> torch.Tensor: ...


# 使用 torch.distributed 的分布式实现。
# 使用 PyTorch 内置分布式操作实现 all_reduce 和 all_gather。
@dataclass
class TorchDistributedImpl(DistributedImpl):
    def all_reduce(self, x: torch.Tensor) -> torch.Tensor:
        tp_size = dist.get_world_size()
        if tp_size == 1:
            return x
        dist.all_reduce(x, op=dist.ReduceOp.SUM)
        return x

    def all_gather(self, x: torch.Tensor) -> torch.Tensor:
        tp_size = dist.get_world_size()
        if tp_size == 1:
            return x
        shape = list(x.shape)
        shape[0] = shape[0] * tp_size
        out = torch.empty(shape, dtype=x.dtype, device=x.device)
        dist.all_gather_into_tensor(out, x)
        return out


# 使用 PyNCCL 的分布式实现。
# 封装 PyNCCLCommunicator，提供高性能的 all_reduce 和 all_gather 操作。
@dataclass
class PyNCCLDistributedImpl(DistributedImpl):
    comm: PyNCCLCommunicator

    def all_reduce(self, x: torch.Tensor) -> torch.Tensor:
        self.comm.all_reduce(x, "sum")
        return x

    def all_gather(self, x: torch.Tensor) -> torch.Tensor:
        from .info import get_tp_info

        world_size = get_tp_info().size
        output_shape = list(x.shape)
        output_shape[0] *= world_size
        result = x.new_empty(output_shape)
        self.comm.all_gather(result, x)
        return result


# 主分布式通信器，带插件栈。
# 管理 DistributedImpl 插件列表，使用最后一个插件执行操作。
class DistributedCommunicator:
    plugins: List[DistributedImpl] = [TorchDistributedImpl()]

    def all_reduce(self, x: torch.Tensor) -> torch.Tensor:
        return self.plugins[-1].all_reduce(x)

    def all_gather(self, x: torch.Tensor) -> torch.Tensor:
        return self.plugins[-1].all_gather(x)


# 启用 PyNCCL 分布式通信的函数。
# 初始化 PyNCCL 并将 PyNCCLDistributedImpl 插件添加到栈中。
def enable_pynccl_distributed(
    tp_info: DistributedInfo, tp_cpu_group: torch.distributed.ProcessGroup, max_bytes: int
) -> None:
    """
    启用基于 PyNCCL 的 tensor parallelism 分布式通信。
    """
    if tp_info.size == 1:
        return
    from minisgl.kernel import init_pynccl

    comm = init_pynccl(
        tp_rank=tp_info.rank,
        tp_size=tp_info.size,
        tp_cpu_group=tp_cpu_group,
        max_size_bytes=max_bytes,
    )

    DistributedCommunicator.plugins.append(PyNCCLDistributedImpl(comm))


# 销毁所有分布式通信插件的函数。
# 清除插件栈，释放资源。
def destroy_distributed() -> None:
    """
    销毁所有分布式通信插件。
    """
    DistributedCommunicator.plugins = []
