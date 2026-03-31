# =============================================================================
# kernel/store.py — 批量 KV 缓存存储内核 (KV Cache Store Kernel)
#
# 职责：
#   提供 store_cache() 函数，将新计算的 Key/Value 张量批量写入
#   预分配的 KV 缓存池中指定位置。这是大语言模型推理时 KV cache
#   管理的核心操作，用于 prefill/decode 阶段的缓存更新。
#
# 实现：
#   使用 CUDA 内核将 k/v 张量按 indices 指示的位置散写到缓存中，
#   避免 Python 层面的逐 token 循环写入，充分利用 GPU 并行性。
#   使用 TVM FFI JIT 编译，支持模板化内核参数。
# =============================================================================
from __future__ import annotations

from functools import lru_cache
from typing import TYPE_CHECKING

from .utils import KernelConfig, load_jit, make_cpp_args

# --- 类型检查时导入，运行时不引入依赖 ---
if TYPE_CHECKING:
    import torch
    from tvm_ffi import Module

# --- 默认内核启动配置 ---
DEFAULT_INDEX_KERNEL_CONFIG = KernelConfig(num_threads=128, max_occupancy=1, use_pdl=False)


@lru_cache(maxsize=None)
def _jit_store_module(
    element_size: int,
    *,
    config: KernelConfig = DEFAULT_INDEX_KERNEL_CONFIG,
) -> Module:
    # JIT 编译并缓存 store CUDA 内核模块
    # element_size: 每个 token 的 KV 缓存条目字节大小 (num_heads * head_dim * dtype_size)
    # config: 内核启动配置
    # Returns: 编译后的 TVM FFI Module，可通过 .launch() 调用内核

    args = make_cpp_args(element_size, *config)
    return load_jit(
        "store",
        *args,
        cuda_files=["store.cu"],
        # 注册 CUDA 内核入口点：StoreKernel<...>::run
        cuda_wrappers=[("launch", f"StoreKernel<{args}>::run")],
    )


def store_cache(
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    indices: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
) -> None:
    # 将新的 K/V 张量批量存储到 KV 缓存池中
    # 这是 decode 阶段的核心操作：将当前 step 新生成的 K/V 值
    # 写入缓存池中对应 token 的位置，供后续 attention 计算使用
    # Args:
    #   k_cache: Key 缓存张量，形状 [num_tokens, flattened_kv_dim]
    #   v_cache: Value 缓存张量，形状 [num_tokens, flattened_kv_dim]
    #   indices: 目标位置索引张量，1-D int tensor
    #   k: 要写入的新 Key 张量
    #   v: 要写入的新 Value 张量

    # --- 将缓存张量展平为 2D 以便内核处理 ---
    num_tokens = k_cache.shape[0]
    k_cache = k_cache.view(num_tokens, -1)
    v_cache = v_cache.view(num_tokens, -1)

    # --- 计算每个条目的字节大小并启动内核 ---
    element_size = k_cache.shape[1] * k_cache.element_size()
    module = _jit_store_module(element_size)
    module.launch(k_cache, v_cache, indices, k, v)
