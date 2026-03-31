###############################################################################
# io.py — 调度器 I/O（ZMQ 通信层）
#
# SchedulerIOMixin 是一个 mixin 类，提供调度器的网络通信层。
# 使用 ZeroMQ IPC socket 进行进程间通信：
#
#   Tokenizer (前端) ──[ZmqPullQueue]──▶ Scheduler
#   Scheduler          ──[ZmqPushQueue]──▶ Detokenizer (后端)
#
# 在多 rank tensor-parallel 模式下，rank 0 通过 Pub/sub socket 额外将
# 接收到的消息广播给其他 rank，确保所有 rank 以锁步方式处理相同的请求。
#
# 消息流程：
#   1. receive_msg(blocking) — 从 tokenizer 拉取消息（或多 rank 下的广播通道）。
#      阻塞模式先调用 run_when_idle()，使调度器在等待时可执行后台任务。
#   2. send_result(reply)   — 推送反序列化结果。
#      仅 rank 0 实际发送；非主 rank 为空操作。
#   3. sync_all_ranks()     — TP rank 间的 barrier（用于关闭时同步）。
#
# 调用关系：
#   Scheduler.__init__()  → SchedulerIOMixin.__init__() 初始化 ZMQ socket。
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
# SchedulerIOMixin — 为 Scheduler 提供基于 ZMQ 的 I/O 功能的 mixin。
# ---------------------------------------------------------------------------
class SchedulerIOMixin:
    """
    Scheduler I/O 操作的 mixin 类。

    此类处理调度器与 tokenizer 之间的通信。

    公共工具方法：
        receive_msg: 从 tokenizer 接收消息。
        send_result: 将结果发送回 tokenizer。
        sync_all_ranks: 在 CPU 端同步所有 TP rank。
    """

    def __init__(self, config: SchedulerConfig, tp_cpu_group: torch.distributed.ProcessGroup):
        tp_info = config.tp_info
        # tp_cpu_group: torch.distributed.ProcessGroup，用于 CPU 端 all-reduce/barrier。
        self.tp_cpu_group: Final = tp_cpu_group

        # ---- 离线模式：禁用所有网络通信（用于测试） ----
        if config.offline_mode:
            self.receive_msg = self.offline_receive_msg
            self.send_result = self.offline_send_result
            return  # 提前退出

        # ---- 在线模式：设置 ZMQ socket ----
        if tp_info.is_primary():
            # Pull 队列：从 tokenizer 进程接收消息。
            self._recv_from_tokenizer: Final = ZmqPullQueue(
                config.zmq_backend_addr,
                create=True,
                decoder=BaseBackendMsg.decoder,
            )
            # Push 队列：发送反序列化结果。
            self._send_into_tokenizer: Final = ZmqPushQueue(
                config.zmq_detokenizer_addr,
                create=config.backend_create_detokenizer_link,
                encoder=BaseTokenizerMsg.encoder,
            )

        # ---- 根据 TP 大小选择接收/发送策略 ----
        recv = self._recv_msg_single_rank
        send = self._reply_tokenizer_rank0
        if tp_info.size > 1:
            if tp_info.is_primary():
                recv = self._recv_msg_multi_rank0
                # Pub 队列：向所有其他 TP rank 广播原始消息。
                self._send_into_ranks: Final = ZmqPubQueue(
                    config.zmq_scheduler_broadcast_addr, create=True, encoder=BaseBackendMsg.encoder
                )
            else:
                recv = self._recv_msg_multi_rank1
                send = self._reply_tokenizer_rank1
                # Sub 队列：接收来自 rank 0 的广播消息。
                self._recv_from_rank0: Final = ZmqSubQueue(
                    config.zmq_scheduler_broadcast_addr,
                    create=False,
                    decoder=BaseBackendMsg.decoder,
                )

        # 将选中的策略绑定为实例方法。
        self.receive_msg = recv
        self.send_result = send

    # ---- 抽象 / 离线钩子（必须在子类中重写） ----
    def run_when_idle(self):
        """调度器阻塞等待消息时调用。"""
        raise NotImplementedError("should be implemented")

    def offline_receive_msg(self, blocking: bool = False) -> List[BaseBackendMsg]:
        """离线模式消息接收（必须重写）。"""
        raise NotImplementedError("should be implemented")

    def offline_send_result(self, reply: BatchTokenizerMsg) -> None:
        """离线模式结果发送（必须重写）。"""
        raise NotImplementedError("should be implemented")

    # ---- 同步 ----
    def sync_all_ranks(self) -> None:
        """CPU 端跨所有 TP rank 的 barrier 同步。"""
        self.tp_cpu_group.barrier().wait()

    # ---- 单 rank 接收 ----
    def _recv_msg_single_rank(self, blocking: bool = False) -> List[BaseBackendMsg]:
        """单 rank 模式下接收消息（直接从 tokenizer 拉取）。"""
        pending_msgs: List[BaseBackendMsg] = []
        if blocking:
            self.run_when_idle()
            pending_msgs.append(self._recv_from_tokenizer.get())
        while not self._recv_from_tokenizer.empty():
            pending_msgs.append(self._recv_from_tokenizer.get())
        return pending_msgs

    # ---- 多 rank 接收（rank 0） ----
    def _recv_msg_multi_rank0(self, blocking: bool = False) -> List[BaseBackendMsg]:
        """
        Rank 0：从 tokenizer 接收消息，然后将原始字节广播给其他 rank，
        使它们独立解码相同的消息。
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

        # 向所有 rank 广播原始消息数量
        src_tensor = torch.tensor(len(pending_raw_msgs))
        self.tp_cpu_group.broadcast(src_tensor, root=0).wait()

        for raw in pending_raw_msgs:
            self._send_into_ranks.put_raw(raw)
            pending_msgs.append(self._recv_from_tokenizer.decode(raw))
        return pending_msgs

    # ---- 多 rank 接收（非主 rank） ----
    def _recv_msg_multi_rank1(self, blocking: bool = False) -> List[BaseBackendMsg]:
        """
        非主 rank：接收来自 rank 0 的广播消息。
        先同步消息数量，然后拉取对应数量的消息。
        """
        pending_msgs: List[BaseBackendMsg] = []
        if blocking:
            self.run_when_idle()
            pending_msgs.append(self._recv_from_rank0.get())

        # 确保所有 rank 拥有相同数量的原始消息
        dst_tensor = torch.tensor(-1)
        self.tp_cpu_group.broadcast(dst_tensor, root=0).wait()
        dst_length = int(dst_tensor.item())

        for _ in range(dst_length):
            pending_msgs.append(self._recv_from_rank0.get())
        return pending_msgs

    # ---- 发送结果（仅 rank 0） ----
    def _reply_tokenizer_rank0(self, reply: BatchTokenizerMsg) -> None:
        """将反序列化结果推送到 tokenizer 进程。"""
        num_reply = len(reply.data)
        logger.debug_rank0(f"Replying to tokenizer: {num_reply} messages")
        if num_reply == 1:
            self._send_into_tokenizer.put(reply.data[0])
        elif num_reply > 1:
            self._send_into_tokenizer.put(reply)

    def _reply_tokenizer_rank1(self, reply: BatchTokenizerMsg) -> None:
        """非主 rank：空操作（仅 rank 0 发送结果）。"""
        _ = reply  # do nothing for non-primary ranks
