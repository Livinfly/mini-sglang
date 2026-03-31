# =============================================================================
# kernel/radix.py — 基数树节点快速比较内核 (Radix Tree Fast Compare)
#
# 职责：
#   提供 fast_compare_key() 函数，用于基数树 (Radix Tree) 中节点 key 的
#   快速相等性比较。基数树是 prefix caching 的核心数据结构，用于高效
#   存储和检索 KV cache 的前缀复用。
#
# 实现：
#   使用 C++ AOT 编译（非 JIT），在 CPU 上执行逐元素比较。
#   输入为两个 1-D int CPU 张量，返回是否完全相等。
# =============================================================================
from __future__ import annotations

from functools import lru_cache
from typing import TYPE_CHECKING

from .utils import load_aot

# --- 类型检查时导入，运行时不引入依赖 ---
if TYPE_CHECKING:
    import torch
    from tvm_ffi import Module


@lru_cache(maxsize=None)
def _load_radix_module() -> Module:
    # 加载并缓存 radix C++ AOT 编译模块
    return load_aot("radix", cpp_files=["radix.cpp"])


def fast_compare_key(x: torch.Tensor, y: torch.Tensor) -> int:
    # 快速比较两个 1-D int CPU 张量是否相等
    # 用于基数树节点的 key 比较，判断两个 token 序列是否相同，
    # 从而决定是否可以复用前缀的 KV cache
    # compare 2 1-D int cpu tensors for equality
    return _load_radix_module().fast_compare_key(x, y)
