###############################################################################
# prefill.py — Prefill 调度
#
# 此模块处理新请求的接收和 prefill 批次构建。
#
# 关键类：
#   ChunkedReq      – 当请求输入过长无法在一次前向传播中处理时使用的 Req 子类。
#                     在所有分块完成之前，它不会被加入 decode 集合。
#   PrefillAdder    – 有状态的辅助类，尝试逐个将请求加入当前 prefill 批次，
#                     同时遵守 token 预算和可用缓存/表槽位限制。
#   PrefillManager  – 拥有待处理请求队列，编排每次迭代的 prefill 调度。
#
# 数据流概览：
#   1. UserMsg 到达 → PrefillManager.add_one_req() 将 PendingReq 追加到 pending_list。
#   2. schedule_next_batch() 使用当前预算创建 PrefillAdder，
#      遍历 pending_list，对每个请求调用 try_add_one()。
#   3. try_add_one() 要么复用分块请求的已有分配，要么调用 _try_allocate_one()
#      获取新的缓存 + 表资源。
#   4. _add_one_req() 将 token ID 复制到 token_pool，计算分块大小，
#      并返回 Req 或 ChunkedReq。
#
# 调用关系：
#   Scheduler._schedule_next_batch() → PrefillManager.schedule_next_batch()
#   Scheduler._process_one_msg()     → PrefillManager.add_one_req()
#   PrefillAdder._try_allocate_one() → CacheManager.match_req() / lock()
#   PrefillAdder._add_one_req()      → TableManager.token_pool（写入 ID）
###############################################################################

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, List, Tuple

import torch
from minisgl.core import Batch, Req
from minisgl.utils import init_logger

from .utils import PendingReq

if TYPE_CHECKING:
    from minisgl.kvcache import BaseCacheHandle
    from minisgl.message import UserMsg

    from .cache import CacheManager
    from .decode import DecodeManager
    from .table import TableManager

logger = init_logger(__name__)


# ---------------------------------------------------------------------------
# ChunkedReq — 表示 prefill 被拆分为多个分块的请求。
# 重写 can_decode() → False，使 decode 管理器在调度器在最终分块后
# 将其提升为完整 Req 之前忽略它。
# ---------------------------------------------------------------------------
class ChunkedReq(Req):
    def append_host(self, next_token: torch.Tensor) -> None:
        raise NotImplementedError("ChunkedReq should be sampled")

    def can_decode(self) -> bool:
        return False


# ---------------------------------------------------------------------------
# PrefillAdder — 在 token 和资源预算范围内迭代构建 prefill 批次。
# 作为一次性辅助工具在 schedule_next_batch() 内部使用。
# ---------------------------------------------------------------------------
@dataclass
class PrefillAdder:
    token_budget: int  # 本次迭代剩余可处理的 token 数量
    reserved_size: int  # 为正在执行的 decode 预留的页数
    cache_manager: CacheManager
    table_manager: TableManager

    def _try_allocate_one(self, req: PendingReq) -> Tuple[BaseCacheHandle, int] | None:
        """
        尝试为新请求分配缓存页和表槽位。
        成功时返回 (cache_handle, table_idx)，失败时返回 None。
        """
        if self.table_manager.available_size == 0:
            return None

        handle, match_indices = self.cache_manager.match_req(req)
        cached_len = handle.cached_len
        # TODO: 更好的预估策略
        extend_len = req.input_len - cached_len
        estimated_len = extend_len + req.output_len

        if estimated_len + self.reserved_size > self.cache_manager.available_size:
            return None
        self.cache_manager.lock(handle)
        if estimated_len + self.reserved_size > self.cache_manager.available_size:
            return self.cache_manager.unlock(handle)

        table_idx = self.table_manager.allocate()
        if cached_len > 0:  # NOTE: 设置已缓存部分
            device_ids = self.table_manager.token_pool[table_idx][:cached_len]
            page_entry = self.table_manager.page_table[table_idx][:cached_len]
            device_ids.copy_(req.input_ids[:cached_len].pin_memory(), non_blocking=True)
            page_entry.copy_(match_indices)

        return handle, table_idx

    def _add_one_req(
        self,
        pending_req: PendingReq,
        cache_handle: BaseCacheHandle,
        table_idx: int,
        cached_len: int,
    ) -> Req:
        """
        为给定的待处理请求创建 Req（或 ChunkedReq），
        将新的（未缓存的）token ID 复制到 token_pool 中。
        """
        remain_len = pending_req.input_len - cached_len
        chunk_size = min(self.token_budget, remain_len)
        is_chunked = chunk_size < remain_len
        CLS = ChunkedReq if is_chunked else Req
        self.token_budget -= chunk_size
        self.reserved_size += remain_len + pending_req.output_len
        # NOTE: 只更新 token id；新页将在调度器中分配
        _slice = slice(cached_len, cached_len + chunk_size)
        device_ids = self.table_manager.token_pool[table_idx][_slice]
        device_ids.copy_(pending_req.input_ids[_slice].pin_memory(), non_blocking=True)
        return CLS(
            input_ids=pending_req.input_ids[: cached_len + chunk_size],
            table_idx=table_idx,
            cached_len=cached_len,
            output_len=pending_req.output_len,
            uid=pending_req.uid,
            cache_handle=cache_handle,
            sampling_params=pending_req.sampling_params,
        )

    def try_add_one(self, pending_req: PendingReq) -> Req | None:
        """
        尝试将一个待处理请求加入当前 prefill 批次。
        成功时返回 Req/ChunkedReq，预算耗尽时返回 None。
        """
        if self.token_budget <= 0:
            return None

        # 如果此请求之前被分块过，复用其分配。
        if chunked_req := pending_req.chunked_req:
            return self._add_one_req(
                pending_req=pending_req,
                cache_handle=chunked_req.cache_handle,
                table_idx=chunked_req.table_idx,
                cached_len=chunked_req.cached_len,
            )

        # 否则，分配新的资源。
        if resource := self._try_allocate_one(pending_req):
            cache_handle, table_idx = resource
            return self._add_one_req(
                pending_req=pending_req,
                cache_handle=cache_handle,
                table_idx=table_idx,
                cached_len=cache_handle.cached_len,
            )

        return None


# ---------------------------------------------------------------------------
# PrefillManager — 拥有待处理请求队列，通过 schedule_next_batch()
# 生成 prefill 批次。
# ---------------------------------------------------------------------------
@dataclass
class PrefillManager:
    cache_manager: CacheManager
    table_manager: TableManager
    decode_manager: DecodeManager
    # pending_list: 等待进行 prefill 的请求。
    pending_list: List[PendingReq] = field(default_factory=list)

    def add_one_req(self, req: UserMsg) -> None:
        """将新到达的 UserMsg 追加到待处理队列。"""
        self.pending_list.append(PendingReq(req.uid, req.input_ids, req.sampling_params))

    def schedule_next_batch(self, prefill_budget: int) -> Batch | None:
        """
        从待处理队列构建并返回 prefill Batch。
        遵守 token 预算并为正在执行的 decode 预留页。
        """
        if len(self.pending_list) == 0:
            return None

        # 因正在执行的 decode 而产生的预估偏移
        adder = PrefillAdder(
            token_budget=prefill_budget,
            reserved_size=self.decode_manager.inflight_tokens,
            cache_manager=self.cache_manager,
            table_manager=self.table_manager,
        )
        reqs: List[Req] = []
        chunked_list: List[PendingReq] = []
        for pending_req in self.pending_list:
            if req := adder.try_add_one(pending_req):
                pending_req.chunked_req = None
                if isinstance(req, ChunkedReq):
                    pending_req.chunked_req = req
                    chunked_list.append(pending_req)
                reqs.append(req)
            else:
                break  # 无法添加更多请求
        if len(reqs) == 0:
            return None
        # 重建待处理列表：分块（未完成的）在前，剩余的在后。
        self.pending_list = chunked_list + self.pending_list[len(reqs) :]
        return Batch(reqs=reqs, phase="prefill")

    @property
    def runnable(self) -> bool:
        """有待处理的 prefill 请求时为 True。"""
        return len(self.pending_list) > 0
