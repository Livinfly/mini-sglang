###############################################################################
# cache.py — Cache Management Layer
#
# CacheManager wraps BaseCacheManager (from minisgl.kvcache/) and provides a
# higher-level interface for page allocation, deallocation, prefix matching,
# and eviction. It sits between the scheduler and the low-level KV cache.
#
# Data-flow overview:
#   1. allocate(needed_len) → returns a 1-D tensor of page indices.
#      If free slots are insufficient, evicts from the prefix cache first.
#   2. match_req(req) → finds a cached prefix for the request's input tokens
#      and returns (cache_handle, matched_page_indices).
#   3. free_and_cache_finished_req(...) → inserts the finished request's KV
#      pages into the prefix cache for future reuse, then frees surplus pages.
#   4. check_integrity() → verifies free_slots + cached pages == num_pages.
#
# Call relationships:
#   PrefillManager._try_allocate_one() → CacheManager.match_req()
#   Scheduler._prepare_batch()         → CacheManager.allocate()
#   Scheduler._process_last_data()     → CacheManager.free_and_cache_finished_req()
###############################################################################

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from minisgl.kvcache import BaseCacheHandle, create_cache_manager

if TYPE_CHECKING:
    from .utils import PendingReq


# ---------------------------------------------------------------------------
# CacheManager — manages physical cache pages and the prefix-cache backend.
# ---------------------------------------------------------------------------
class CacheManager:
    # ---- Initialization ----
    def __init__(self, device: torch.device, num_pages: int, type: str):
        # TODO: support page_size > 1
        # _free_slots: 1-D tensor of currently-unused page indices.
        self._free_slots = torch.arange(num_pages, dtype=torch.int32, device=device)
        self.device = device
        # manager: the underlying prefix-cache backend (e.g. radix tree).
        self.manager = create_cache_manager(device=device, type=type)
        self.num_pages = num_pages

    # ---- Low-level helpers ----
    def _free(self, indices: torch.Tensor) -> None:
        """Return page indices back to the free-slot pool."""
        if len(indices) > 0:
            self._free_slots = torch.cat([self._free_slots, indices])

    # ---- Prefix matching ----
    def match_req(self, req: PendingReq):
        """Find a cached prefix for the request; returns (handle, matched_indices)."""
        input_len = req.input_len
        assert input_len > 0, "Input length must be greater than 0."
        return self.manager.match_prefix(req.input_ids[: input_len - 1])

    # ---- Capacity queries ----
    @property
    def available_size(self) -> int:
        """Total pages available = evictable (in cache) + free (unallocated)."""
        return self.manager.size_info.evictable_size + len(self._free_slots)

    # ---- Lock / unlock (prevent eviction of in-use handles) ----
    def lock(self, handle: BaseCacheHandle) -> None:
        """Pin a cache handle so the prefix cache won't evict it."""
        self.manager.lock_handle(handle, unlock=False)

    def unlock(self, handle: BaseCacheHandle) -> None:
        """Unpin a cache handle so it can be evicted if needed."""
        self.manager.lock_handle(handle, unlock=True)

    # ---- Allocation & eviction ----
    def allocate(self, needed_len: int) -> torch.Tensor:
        """
        Allocate `needed_len` page indices.  Returns a 1-D int32 tensor.

        If free slots are insufficient, evicts from the prefix cache first.
        """
        if needed_len <= (free_len := len(self._free_slots)):
            allocated = self._free_slots[:needed_len]
            self._free_slots = self._free_slots[needed_len:]
            return allocated

        # NOTE: len(evicted) + free_len >= needed_len
        evicted = self.manager.evict(needed_len - free_len)
        merged = torch.cat([self._free_slots, evicted])
        assert len(merged) >= needed_len, "Eviction did not free enough space."

        allocated = merged[:needed_len]
        self._free_slots = merged[needed_len:]
        return allocated

    # ---- Finished-request cleanup ----
    def free_and_cache_finished_req(
        self,
        old_handle: BaseCacheHandle,
        input_ids: torch.Tensor,
        indices: torch.Tensor,
    ) -> None:
        """
        Insert a finished request's KV pages into the prefix cache for reuse,
        then return any surplus pages to the free pool.
        """
        in_cache_len = self.manager.insert_prefix(input_ids, indices)
        self._free(indices[old_handle.cached_len : in_cache_len])
        self.unlock(old_handle)

    # ---- Integrity check ----
    def check_integrity(self) -> None:
        """Verify that free_slots + cached pages == num_pages (no leaks)."""
        self.manager.check_integrity()
        if len(self._free_slots) + self.manager.size_info.total_size != self.num_pages:
            raise RuntimeError(
                "CacheManager integrity check failed:"
                f" free_slots({len(self._free_slots)}) +"
                f" total_size({self.manager.size_info.total_size}) != num_pages({self.num_pages})"
            )
