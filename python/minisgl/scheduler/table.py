###############################################################################
# table.py — Page Table & Token Pool Management
#
# TableManager owns two GPU tensors of shape [max_running_reqs, seq_len]:
#
#   page_table  – maps each (request, position) to a physical cache page index.
#                 The scheduler writes out_loc into page_table before each
#                 forward pass so the attention backend knows where to read
#                 cached KV and write new KV.
#   token_pool  – stores token IDs for every request slot on GPU.
#                 Used by the scheduler to load input_ids (prefill) and write
#                 next_tokens (decode) without host-device synchronization.
#
# Slot allocation is a simple free-list (pop / append).
#
# Call relationships:
#   Scheduler.__init__()         → TableManager(max_running_req, engine.page_table)
#   PrefillAdder._try_allocate() → TableManager.allocate()
#   Scheduler._prepare_batch()   → writes to page_table via indices
#   Scheduler._process_last_data() → TableManager.free()
###############################################################################

import torch


# ---------------------------------------------------------------------------
# TableManager — manages request slots, page_table, and token_pool.
# ---------------------------------------------------------------------------
class TableManager:
    def __init__(self, max_running_reqs: int, page_table: torch.Tensor) -> None:
        self._max_running_reqs = max_running_reqs
        # _free_slots: list of available slot indices (LIFO free-list).
        self._free_slots = list(range(max_running_reqs))
        # page_table: [max_running_reqs, seq_len] — shared with the engine.
        self.page_table = page_table
        # token_pool: same shape as page_table, stores token IDs on GPU.
        self.token_pool = torch.empty_like(page_table, dtype=torch.int32)

    @property
    def available_size(self) -> int:
        """Number of free request slots."""
        return len(self._free_slots)

    def allocate(self) -> int:
        """Pop and return one free slot index."""
        return self._free_slots.pop()

    def free(self, slot: int) -> None:
        """Return a slot index back to the free-list."""
        self._free_slots.append(slot)
