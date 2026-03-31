# =============================================================================
# __init__.py - Utils 包公共接口
# =============================================================================
#
# 本文件重新导出子模块中的所有公共符号，为 utils 包提供一个单一的导入点。
# 所有公共工具可通过以下方式访问：
#
#   from minisgl.utils import init_logger, Registry, ZmqPushQueue, ...
#
# 导出的符号：
#   - 日志：init_logger
#   - 架构检测：is_arch_supported, is_sm_sm90_supported, is_sm100_supported
#   - HuggingFace：cached_load_hf_config
#   - 数学工具：divide_even, divide_up, divide_down
#   - 哨兵值：UNSET, Unset
#   - 装饰器：call_if_main
#   - PyTorch：torch_dtype, nvtx_annotate
#   - 注册表：Registry
#   - IPC 队列：ZmqPushQueue, ZmqPullQueue, ZmqPubQueue, ZmqSubQueue,
#                 ZmqAsyncPushQueue, ZmqAsyncPullQueue
# =============================================================================

from .arch import is_arch_supported, is_sm90_supported, is_sm100_supported
from .hf import cached_load_hf_config
from .logger import init_logger
from .misc import UNSET, Unset, call_if_main, divide_down, divide_even, divide_up
from .mp import (
    ZmqAsyncPullQueue,
    ZmqAsyncPushQueue,
    ZmqPubQueue,
    ZmqPullQueue,
    ZmqPushQueue,
    ZmqSubQueue,
)
from .registry import Registry
from .torch_utils import nvtx_annotate, torch_dtype

__all__ = [
    "cached_load_hf_config",
    "init_logger",
    "is_arch_supported",
    "is_sm90_supported",
    "is_sm100_supported",
    "call_if_main",
    "divide_even",
    "divide_up",
    "divide_down",
    "UNSET",
    "Unset",
    "torch_dtype",
    "nvtx_annotate",
    "Registry",
    "ZmqPushQueue",
    "ZmqPullQueue",
    "ZmqPubQueue",
    "ZmqSubQueue",
    "ZmqAsyncPushQueue",
    "ZmqAsyncPullQueue",
]
