# =============================================================================
# kernel/pynccl.py — 自定义 NCCL 通信器 (Custom NCCL Communicator)
#
# 职责：
#   提供 init_pynccl() 函数和 PyNCCLCommunicator 接口，封装 NCCL 集合通信操作，
#   支持 Tensor Parallelism (TP) 场景下的 all_reduce 和 all_gather。
#   支持对称内存 (symmetric memory) 缓冲区，优化跨 GPU 通信性能。
#
# 实现：
#   - 使用 CUDA + NCCL C++ AOT 编译，通过 TVM FFI 暴露 Python 接口
#   - TP rank 0 负责创建 NCCL unique ID 并通过 torch.distributed 广播
#   - PyNCCLCommunicator 是抽象接口类（仅类型检查时定义）
# =============================================================================
from __future__ import annotations

from functools import lru_cache
from typing import TYPE_CHECKING, Any, Literal

from minisgl.env import ENV

from .utils import load_aot

# --- 类型检查时定义 PyNCCLCommunicator 抽象接口 ---
if TYPE_CHECKING:
    from abc import abstractmethod

    import torch
    from tvm_ffi import Module

    class PyNCCLCommunicator:
        @abstractmethod
        def all_reduce(self, input: torch.Tensor, op: Literal["sum"]) -> None: ...
        @abstractmethod
        def all_gather(self, output: torch.Tensor, input: torch.Tensor) -> None: ...
        @abstractmethod
        def get_buffer(self) -> int: ...

else:
    # 运行时退化为 Any，实际类型由 FFI 注册决定
    PyNCCLCommunicator = Any


@lru_cache(maxsize=None)
def _load_nccl_module() -> Module:
    # 加载并缓存 NCCL CUDA AOT 编译模块，链接 libnccl
    return load_aot("pynccl", cuda_files=["pynccl.cu"], extra_ldflags=["-lnccl"])


@lru_cache(maxsize=None)
def _get_pynccl_wrapper_cls():
    # 获取并缓存 TVM FFI 注册的 NCCLWrapper Python 封装类
    import tvm_ffi

    @tvm_ffi.register_object("minisgl.NCCLWrapper")
    class PyNCCLImpl(tvm_ffi.Object):
        def __init__(self, *args):
            self.__ffi_init__(*args)

    return PyNCCLImpl


def init_pynccl(
    *,
    tp_rank: int,
    tp_size: int,
    tp_cpu_group: torch.distributed.ProcessGroup,
    max_size_bytes: int = 0,
) -> PyNCCLCommunicator:
    # 初始化 NCCL 通信器，支持 Tensor Parallelism 通信
    # 流程：rank 0 创建 NCCL unique ID -> 广播给所有 rank -> 各 rank 初始化 communicator
    import torch

    # --- 限制缓冲区大小不超过环境变量配置的最大值 ---
    max_size_bytes = min(max_size_bytes, ENV.PYNCCL_MAX_BUFFER_SIZE.value)

    module = _load_nccl_module()
    cls = _get_pynccl_wrapper_cls()

    # --- rank 0 创建 NCCL unique ID 并广播给所有 rank ---
    if tp_rank == 0:
        id_list = [module.create_nccl_uid()]
        torch.distributed.broadcast_object_list(
            id_list,
            src=0,
            group=tp_cpu_group,
        )
    else:
        id_list = [None]
        torch.distributed.broadcast_object_list(
            id_list,
            src=0,
            group=tp_cpu_group,
        )

    nccl_id = id_list[0]
    assert not nccl_id is None, f"Failed to get NCCL unique ID on {tp_rank = }"

    # --- 使用 NCCL unique ID 初始化通信器 ---
    # bypass type checking for the FFI object
    return cls(tp_rank, tp_size, max_size_bytes, nccl_id)  # type: ignore
