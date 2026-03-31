###############################################################################
# decode.py — Decode Scheduling
#
# DecodeManager manages the set of requests that are currently in the decode
# phase (i.e., generating one token per iteration).  It is intentionally
# simple: every runnable request is always included in the decode batch.
#
# Key responsibilities:
#   - add_reqs()     : register requests whose prefill is complete.
#   - remove_req()   : remove a finished request from the running set.
#   - schedule_next_batch() : collect all running requests into a Batch.
#   - inflight_tokens : total remaining tokens across all running requests;
#                       used by PrefillAdder to reserve cache pages.
#
# Call relationships:
#   Scheduler._forward()        → DecodeManager.add_reqs() (after forward pass)
#   Scheduler._process_last_data() → DecodeManager.remove_req() (on finish)
#   Scheduler._schedule_next_batch() → DecodeManager.schedule_next_batch()
#   PrefillManager.schedule_next_batch() reads DecodeManager.inflight_tokens
###############################################################################

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Set

from minisgl.core import Batch, Req


# ---------------------------------------------------------------------------
# DecodeManager — lightweight container for active decode requests.
# ---------------------------------------------------------------------------
@dataclass
class DecodeManager:
    # running_reqs: set of requests currently in the decode phase.
    running_reqs: Set[Req] = field(default_factory=set)

    def add_reqs(self, reqs: Iterable[Req]) -> None:
        """Add requests that can decode (filters out ChunkedReqs)."""
        self.running_reqs.update(req for req in reqs if req.can_decode())

    def remove_req(self, req: Req) -> None:
        """Remove a finished request from the running set."""
        self.running_reqs.discard(req)

    @property
    def inflight_tokens(self) -> int:
        """Sum of remaining output tokens across all running requests.
        Used by PrefillManager to reserve cache capacity for decode."""
        return sum(req.remain_len for req in self.running_reqs)

    def schedule_next_batch(self) -> Batch | None:
        """Build a decode Batch from all running requests."""
        if not self.runnable:
            return None
        return Batch(reqs=list(self.running_reqs), phase="decode")

    @property
    def runnable(self) -> bool:
        """True when there is at least one request ready for decode."""
        return bool(self.running_reqs)
