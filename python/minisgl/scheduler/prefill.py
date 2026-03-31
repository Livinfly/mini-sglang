###############################################################################
# prefill.py — Prefill Scheduling
#
# This module handles new request intake and prefill batch construction.
#
# Key classes:
#   ChunkedReq      – A Req subclass used when a request's input is too long
#                     to process in one forward pass.  It is *not* added to
#                     the decode set until all chunks are complete.
#   PrefillAdder    – Stateful helper that tries to add requests one-by-one
#                     into the current prefill batch while respecting the
#                     token budget and available cache/table slots.
#   PrefillManager  – Owns the pending request queue and orchestrates
#                     prefill scheduling each iteration.
#
# Data-flow overview:
#   1. UserMsg arrives → PrefillManager.add_one_req() appends a PendingReq
#      to pending_list.
#   2. schedule_next_batch() creates a PrefillAdder with the current budget
#      and iterates over pending_list, calling try_add_one() per request.
#   3. try_add_one() either reuses a chunked request's existing allocation
#      or calls _try_allocate_one() to acquire new cache + table resources.
#   4. _add_one_req() copies token IDs into token_pool, computes the chunk
#      size, and returns a Req or ChunkedReq.
#
# Call relationships:
#   Scheduler._schedule_next_batch() → PrefillManager.schedule_next_batch()
#   Scheduler._process_one_msg()     → PrefillManager.add_one_req()
#   PrefillAdder._try_allocate_one() → CacheManager.match_req() / lock()
#   PrefillAdder._add_one_req()      → TableManager.token_pool (write IDs)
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
# ChunkedReq — represents a request whose prefill is split across chunks.
# It overrides can_decode() → False so the decode manager ignores it until
# the scheduler promotes it to a full Req after the final chunk.
# ---------------------------------------------------------------------------
class ChunkedReq(Req):
    def append_host(self, next_token: torch.Tensor) -> None:
        raise NotImplementedError("ChunkedReq should be sampled")

    def can_decode(self) -> bool:
        return False


# ---------------------------------------------------------------------------
# PrefillAdder — iteratively builds a prefill batch within token & resource
# budgets.  Used as a one-shot helper inside schedule_next_batch().
# ---------------------------------------------------------------------------
@dataclass
class PrefillAdder:
    token_budget: int  # remaining tokens this iteration can process
    reserved_size: int  # pages reserved for in-flight decode
    cache_manager: CacheManager
    table_manager: TableManager

    def _try_allocate_one(self, req: PendingReq) -> Tuple[BaseCacheHandle, int] | None:
        """
        Attempt to allocate cache pages and a table slot for a new request.
        Returns (cache_handle, table_idx) on success, or None on failure.
        """
        if self.table_manager.available_size == 0:
            return None

        handle, match_indices = self.cache_manager.match_req(req)
        cached_len = handle.cached_len
        # TODO: better estimate policy
        extend_len = req.input_len - cached_len
        estimated_len = extend_len + req.output_len

        if estimated_len + self.reserved_size > self.cache_manager.available_size:
            return None
        self.cache_manager.lock(handle)
        if estimated_len + self.reserved_size > self.cache_manager.available_size:
            return self.cache_manager.unlock(handle)

        table_idx = self.table_manager.allocate()
        if cached_len > 0:  # NOTE: set the cached part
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
        Create a Req (or ChunkedReq) for the given pending request, copying
        the new (uncached) token IDs into token_pool.
        """
        remain_len = pending_req.input_len - cached_len
        chunk_size = min(self.token_budget, remain_len)
        is_chunked = chunk_size < remain_len
        CLS = ChunkedReq if is_chunked else Req
        self.token_budget -= chunk_size
        self.reserved_size += remain_len + pending_req.output_len
        # NOTE: update the tokens ids only; new pages will be allocated in the scheduler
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
        Try to add one pending request into the current prefill batch.
        Returns a Req/ChunkedReq on success, or None if budget is exhausted.
        """
        if self.token_budget <= 0:
            return None

        # If this request was previously chunked, reuse its allocation.
        if chunked_req := pending_req.chunked_req:
            return self._add_one_req(
                pending_req=pending_req,
                cache_handle=chunked_req.cache_handle,
                table_idx=chunked_req.table_idx,
                cached_len=chunked_req.cached_len,
            )

        # Otherwise, allocate fresh resources.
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
# PrefillManager — owns the pending request queue and produces prefill
# batches via schedule_next_batch().
# ---------------------------------------------------------------------------
@dataclass
class PrefillManager:
    cache_manager: CacheManager
    table_manager: TableManager
    decode_manager: DecodeManager
    # pending_list: requests waiting to be prefilled.
    pending_list: List[PendingReq] = field(default_factory=list)

    def add_one_req(self, req: UserMsg) -> None:
        """Append a new incoming UserMsg to the pending queue."""
        self.pending_list.append(PendingReq(req.uid, req.input_ids, req.sampling_params))

    def schedule_next_batch(self, prefill_budget: int) -> Batch | None:
        """
        Build and return a prefill Batch from the pending queue.
        Respects the token budget and reserves pages for in-flight decode.
        """
        if len(self.pending_list) == 0:
            return None

        # estimated offset due to in-flight decode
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
                break  # We cannot add more requests
        if len(reqs) == 0:
            return None
        # Rebuild pending list: chunked (unfinished) first, then remaining.
        self.pending_list = chunked_list + self.pending_list[len(reqs) :]
        return Batch(reqs=reqs, phase="prefill")

    @property
    def runnable(self) -> bool:
        """True when there are pending requests to prefill."""
        return len(self.pending_list) > 0
