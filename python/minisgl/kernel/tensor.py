# =============================================================================
# kernel/tensor.py — 张量形状/数据类型匹配验证 (Tensor Shape & Dtype Validator)
#
# 职责：
#   提供 test_tensor() 函数，用于验证两个张量的形状和数据类型是否匹配。
#   作为内核调用前的防御性检查，确保输入张量的维度和类型符合预期。
#
# 实现：
#   使用 C++ AOT 编译，在 CPU 上执行张量属性比较。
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
def _load_test_tensor_module() -> Module:
    # 加载并缓存 test_tensor C++ AOT 编译模块
    return load_aot("test_tensor", cpp_files=["tensor.cpp"])


def test_tensor(x: torch.Tensor, y: torch.Tensor) -> int:
    # 验证两个张量的形状和数据类型是否匹配
    # 用于内核调用前的输入验证，确保张量维度和类型一致
    # Args: x, y - 待比较的两个张量
    # Returns: 匹配返回非零值，不匹配返回 0
    return _load_test_tensor_module().test(x, y)
