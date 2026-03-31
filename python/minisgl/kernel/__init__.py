# =============================================================================
# kernel/__init__.py — 内核模块统一导出入口
#
# 职责：
#   重新导出所有 CUDA/C++ 内核函数和通信器，供上层模块统一调用。
#   包含：GPU 嵌入查找 (indexing)、KV 缓存存储 (store_cache)、
#         基数树快速比较 (fast_compare_key)、张量验证 (test_tensor)、
#         NCCL 通信器 (init_pynccl / PyNCCLCommunicator)。
# =============================================================================

# --- CUDA GPU 内核 ---
from .index import indexing
from .pynccl import PyNCCLCommunicator, init_pynccl
from .radix import fast_compare_key
from .store import store_cache
from .tensor import test_tensor

# --- 公开 API 列表 ---
__all__ = [
    "indexing",
    "fast_compare_key",
    "store_cache",
    "test_tensor",
    "init_pynccl",
    "PyNCCLCommunicator",
]
