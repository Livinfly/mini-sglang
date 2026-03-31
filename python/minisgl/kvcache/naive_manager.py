# 朴素缓存管理器实现。
# 提供简单的基于页面的分配，不支持前缀共享或驱逐。
# 用作基线或当不需要前缀缓存时使用。

from __future__ import annotations

from typing import Tuple

import torch

from .base import BaseCacheHandle, BaseCacheManager, SizeInfo


# 朴素管理器的简单缓存句柄。
# 除了缓存长度外没有其他状态。
class NaiveCacheHandle(BaseCacheHandle):
    pass


# 不支持前缀共享的朴素缓存管理器。
# 始终返回空匹配，并要求所有 token 都被插入。
class NaiveCacheManager(BaseCacheManager):
    def __init__(self, device: torch.device):
        self.device = device
        self.empty_tensor = torch.empty(0, dtype=torch.int32, device=device)
        super().__init__()

    def match_prefix(self, input_ids: torch.Tensor) -> Tuple[NaiveCacheHandle, torch.Tensor]:
        _ = input_ids  # unused
        return NaiveCacheHandle(0), self.empty_tensor

    def lock_handle(self, handle: BaseCacheHandle, unlock: bool = False) -> None:
        _ = handle, unlock  # unused

    def insert_prefix(self, input_ids: torch.Tensor, indices: torch.Tensor) -> int:
        assert len(indices) == len(input_ids)
        return len(indices)

    def evict(self, size: int) -> torch.Tensor:
        if size == 0:
            return self.empty_tensor
        raise NotImplementedError("NaiveCacheManager does not support eviction.")

    def reset(self) -> None:
        pass

    @property
    def size_info(self) -> SizeInfo:
        return SizeInfo(evictable_size=0, protected_size=0)

    def check_integrity(self) -> None:
        pass
