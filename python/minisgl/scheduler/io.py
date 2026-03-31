###############################################################################
# io.py — Scheduler I/O (ZMQ Communication Layer)
#
# SchedulerIOMixin is a mixin class that provides the scheduler's networking
# layer.  It uses ZeroMQ IPC sockets for inter-process communication:
#
#   Tokenizer (frontend) ──[ZmqPullQueue]──▶ Scheduler
#   Scheduler             ──[ZmqPushQueue]──▶ Detokenizer (backend)
#
# In multi-rank tensor-parallel mode, rank 0 additionally broadcasts
# received messages to other ranks via a Pub/Sub socket so that all ranks
# process the same requests in lock-step.
#
# Message flow:
#   1. receive_msg(blocking) — pull messages from tokenizer (or broadcast
#      channel in multi-rank).  Blocking mode calls run_when_idle() first
#      so the scheduler can do background work while waiting.
#   2. send_result(reply)   — push detokenization results back.
#      Only rank 0 actually sends; non-primary ranks are no-ops.
#   3. sync_all_ranks()     — barrier across TP ranks (used on shutdown).
#
# Call relationships:
#   Scheduler.__init__()  → SchedulerIOMixin.__init__() sets up ZMQ sockets.
#   Scheduler.overlap_loop() / normal_loop() → self.receive_msg()
#   Scheduler._process_last_data() → self.send_result()
#   Scheduler.shutdown()  → self.sync_all_ranks()
###############################################################################

from __future__ import annotations

from typing import TYPE_CHECKING, Final, List

import torch
from minisgl.message import BaseBackendMsg, BaseTokenizerMsg, BatchTokenizerMsg
from minisgl.utils import ZmqPubQueue, ZmqPullQueue, ZmqPushQueue, ZmqSubQueue, init_logger

if TYPE_CHECKING:
    from .config import SchedulerConfig

logger = init_logger(__name__)


# ---------------------------------------------------------------------------
# SchedulerIOMixin — mixin providing ZMQ-based I/O for the Scheduler.
# ---------------------------------------------------------------------------
class SchedulerIOMixin:
    """
    Mixin class for Scheduler I/O operations.

    This class handles the communication between the scheduler and the tokenizer.

    Public Utilities:
        receive_msg: Function to receive messages from the tokenizer.
        send_result: Function to send results back to the tokenizer.
        sync_all_ranks: Function to synchronize all ranks on CPU side.
    """

    def __init__(self, config: SchedulerConfig, tp_cpu_group: torch.distributed.ProcessGroup):
        tp_info = config.tp_info
        # tp_cpu_group: torch.distributed.ProcessGroup for CPU-side all-reduce/barrier.
        self.tp_cpu_group: Final = tp_cpu_group

        # ---- Offline mode: disable all networking (for testing) ----
        if config.offline_mode:
            self.receive_msg = self.offline_receive_msg
            self.send_result = self.offline_send_result
            return  # early exit

        # ---- Online mode: set up ZMQ sockets ----
        if tp_info.is_primary():
            # Pull queue: receives messages from the tokenizer process.
            self._recv_from_tokenizer: Final = ZmqPullQueue(
                config.zmq_backend_addr,
                create=True,
                decoder=BaseBackendMsg.decoder,
            )
            # Push queue: sends detokenization results back.
            self._send_into_tokenizer: Final = ZmqPushQueue(
                config.zmq_detokenizer_addr,
                create=config.backend_create_detokenizer_link,
                encoder=BaseTokenizerMsg.encoder,
            )

        # ---- Select receive/send strategies based on TP size ----
        recv = self._recv_msg_single_rank
        send = self._reply_tokenizer_rank0
        if tp_info.size > 1:
            if tp_info.is_primary():
                recv = self._recv_msg_multi_rank0
                # Pub queue: broadcasts raw messages to all other TP ranks.
                self._send_into_ranks: Final = ZmqPubQueue(
                    config.zmq_scheduler_broadcast_addr, create=True, encoder=BaseBackendMsg.encoder
                )
            else:
                recv = self._recv_msg_multi_rank1
                send = self._reply_tokenizer_rank1
                # Sub queue: receives broadcast messages from rank 0.
                self._recv_from_rank0: Final = ZmqSubQueue(
                    config.zmq_scheduler_broadcast_addr,
                    create=False,
                    decoder=BaseBackendMsg.decoder,
                )

        # Bind the selected strategies as instance methods.
        self.receive_msg = recv
        self.send_result = send

    # ---- Abstract / offline hooks (must be overridden in subclass) ----
    def run_when_idle(self):
        """Called when the scheduler blocks waiting for messages."""
        raise NotImplementedError("should be implemented")

    def offline_receive_msg(self, blocking: bool = False) -> List[BaseBackendMsg]:
        """Offline-mode message receive (must be overridden)."""
        raise NotImplementedError("should be implemented")

    def offline_send_result(self, reply: BatchTokenizerMsg) -> None:
        """Offline-mode result send (must be overridden)."""
        raise NotImplementedError("should be implemented")

    # ---- Synchronization ----
    def sync_all_ranks(self) -> None:
        """CPU-side barrier across all TP ranks."""
        self.tp_cpu_group.barrier().wait()

    # ---- Single-rank receive ----
    def _recv_msg_single_rank(self, blocking: bool = False) -> List[BaseBackendMsg]:
        """Receive messages in single-rank mode (direct pull from tokenizer)."""
        pending_msgs: List[BaseBackendMsg] = []
        if blocking:
            self.run_when_idle()
            pending_msgs.append(self._recv_from_tokenizer.get())
        while not self._recv_from_tokenizer.empty():
            pending_msgs.append(self._recv_from_tokenizer.get())
        return pending_msgs

    # ---- Multi-rank receive (rank 0) ----
    def _recv_msg_multi_rank0(self, blocking: bool = False) -> List[BaseBackendMsg]:
        """
        Rank 0: receive from tokenizer, then broadcast raw bytes to other
        ranks so they decode the same messages independently.
        """
        pending_msgs: List[BaseBackendMsg] = []
        if blocking:
            self.run_when_idle()
            raw = self._recv_from_tokenizer.get_raw()
            self._send_into_ranks.put_raw(raw)
            pending_msgs.append(self._recv_from_tokenizer.decode(raw))

        pending_raw_msgs: List[bytes] = []
        while not self._recv_from_tokenizer.empty():
            pending_raw_msgs.append(self._recv_from_tokenizer.get_raw())

        # broadcast the number of raw messages to all ranks
        src_tensor = torch.tensor(len(pending_raw_msgs))
        self.tp_cpu_group.broadcast(src_tensor, root=0).wait()

        for raw in pending_raw_msgs:
            self._send_into_ranks.put_raw(raw)
            pending_msgs.append(self._recv_from_tokenizer.decode(raw))
        return pending_msgs

    # ---- Multi-rank receive (non-primary ranks) ----
    def _recv_msg_multi_rank1(self, blocking: bool = False) -> List[BaseBackendMsg]:
        """
        Non-primary ranks: receive broadcasted messages from rank 0.
        First synchronizes the message count, then pulls that many messages.
        """
        pending_msgs: List[BaseBackendMsg] = []
        if blocking:
            self.run_when_idle()
            pending_msgs.append(self._recv_from_rank0.get())

        # ensure all ranks have the same number of raw messages
        dst_tensor = torch.tensor(-1)
        self.tp_cpu_group.broadcast(dst_tensor, root=0).wait()
        dst_length = int(dst_tensor.item())

        for _ in range(dst_length):
            pending_msgs.append(self._recv_from_rank0.get())
        return pending_msgs

    # ---- Send results (rank 0 only) ----
    def _reply_tokenizer_rank0(self, reply: BatchTokenizerMsg) -> None:
        """Push detokenization results to the tokenizer process."""
        num_reply = len(reply.data)
        logger.debug_rank0(f"Replying to tokenizer: {num_reply} messages")
        if num_reply == 1:
            self._send_into_tokenizer.put(reply.data[0])
        elif num_reply > 1:
            self._send_into_tokenizer.put(reply)

    def _reply_tokenizer_rank1(self, reply: BatchTokenizerMsg) -> None:
        """Non-primary ranks: no-op (only rank 0 sends results)."""
        _ = reply  # do nothing for non-primary ranks
