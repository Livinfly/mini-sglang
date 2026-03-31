# =============================================================================
# kernel/index.py — GPU 嵌入查找内核 (Embedding Index Kernel)
#
# 职责：
#   提供 indexing() 函数，根据索引张量从权重矩阵中查找对应行，
#   用于大语言模型的 token embedding 查找。支持 TP (Tensor Parallelism)
#   词表范围掩码，使用 TVM FFI JIT 编译 CUDA 内核。
#
# 核心优化：
#   - 根据元素字节大小自动选择 num_splits (1/2/4)，提升内存带宽利用率
#   - 使用 lru_cache 缓存编译后的 CUDA module，避免重复 JIT 编译开销
# =============================================================================
from __future__ import annotations

from functools import lru_cache
from typing import TYPE_CHECKING, Tuple

from .utils import KernelConfig, load_jit, make_cpp_args

# --- 类型检查时导入，运行时不引入依赖 ---
if TYPE_CHECKING:
    import torch
    from tvm_ffi import Module

# --- 默认内核启动配置：128 线程/block，占用率限制为 1，不使用 PDL ---
DEFAULT_INDEX_KERNEL_CONFIG = KernelConfig(num_threads=128, max_occupancy=1, use_pdl=False)


@lru_cache(maxsize=None)
def _jit_index_module(
    element_size: int,
    *,
    num_splits: int = 1,
    config: KernelConfig = DEFAULT_INDEX_KERNEL_CONFIG,
) -> Module:
    # JIT 编译并缓存 index CUDA 内核模块
    # element_size: 每个嵌入向量的字节大小 (embedding_dim * dtype_size)
    # num_splits: 并行切分因子，用于提升内存访问的并行度
    # config: 内核启动配置 (线程数、占用率、PDL 标志)
    # Returns: 编译后的 TVM FFI Module，可通过 .launch() 调用内核

    # 将 Python 参数转为 C++ 模板参数字符串
    args = make_cpp_args(element_size, num_splits, *config)
    return load_jit(
        "index",
        *args,
        cuda_files=["index.cu"],
        # 注册 CUDA 内核入口点：IndexKernel<...>::run
        cuda_wrappers=[("launch", f"IndexKernel<{args}>::run")],
    )


def indexing(
    weights: torch.Tensor,
    indices: torch.Tensor,
    *,
    output: torch.Tensor | None = None,
    vocab_range: Tuple[int, int] | None = None,  # (start, length)
) -> torch.Tensor:
    # GPU 嵌入查找：根据 indices 从 weights 中提取对应行
    # 用于 LLM 的 token embedding 查找，将 token ID 映射到嵌入向量
    # 支持 TP 场景下的词表范围掩码 (vocab_range)，仅查找本地词表分区
    # Args:
    #   weights: 嵌入权重矩阵，形状 [vocab_size, embedding_dim]
    #   indices: 要查找的索引张量，1-D int tensor
    #   output: 可选的预分配输出张量
    #   vocab_range: TP 词表范围 (start, length)，用于掩码越界索引

    # --- 预分配输出张量 ---
    if output is None:
        output = weights.new_empty(indices.shape[0], weights.shape[1])

    # --- 计算每个嵌入向量的字节大小，并选择最优 num_splits ---
    element_size = weights.shape[1] * weights.element_size()
    if element_size % 2048 == 0:
        num_splits = 4  # 大向量：4 路并行
    elif element_size % 1024 == 0:
        num_splits = 2  # 中等向量：2 路并行
    else:
        num_splits = 1  # 小向量：不切分

    # --- 获取 JIT 编译的内核模块并执行 ---
    module = _jit_index_module(element_size, num_splits=num_splits)
    module.launch(weights, indices, output, vocab_range)
    return output
