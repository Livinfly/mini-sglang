###############################################################################
# scheduler.py — 核心调度器（主编排循环）
#
# 这是调度器子系统的核心文件。Scheduler 类拥有推理引擎、所有子管理器
# （缓存、表、prefill、decode）以及将一切串联起来的主调度循环。
#
# 架构概览：
#
#   ┌──────────┐  UserMsg   ┌───────────┐  ZMQ   ┌───────────┐
#   │ Tokenizer ├──────────►│ Scheduler  │───────►│Detokenizer│
#   └──────────┘            │            │        └───────────┘
#                           │  ┌───────┐ │
#                           │  │Engine │ │   （运行模型前向传播）
#                           │  └───────┘ │
#                           │  ┌───────┐ │
#                           │  │Cache  │ │   （prefix 缓存 / 页分配器）
#                           │  │Table  │ │   （page_table + token_pool）
#                           │  │Prefill│ │   （新请求批处理）
#                           │  │Decode │ │   （在途 decode 批处理）
#                           │  └───────┘ │
#                           └───────────┘
#
# 继承关系：
#   Scheduler(SchedulerIOMixin)
#       SchedulerIOMixin 提供 ZMQ receive_msg() / send_result()。
#
# 主循环 (run_forever)：
#   从 server/launch.py 在无限循环中调用。两种模式：
#     • normal_loop  — 简单顺序执行：接收 → 调度 → 前向 → 后处理
#     • overlap_loop — 流水线化：将批次 N 的 GPU 前向与批次 N-1 的
#                      后处理重叠，隐藏 CPU 延迟
#
# 关键数据结构：
#   ForwardInput  — 封装 Batch + 采样参数 + 2D 索引张量
#   ForwardData   — (ForwardInput, ForwardOutput) 对，用于重叠调度
#
# 每次迭代的调用链：
#   run_forever()
#     └─► overlap_loop(last_data) / normal_loop()
#           ├─► receive_msg()           [SchedulerIOMixin]
#           ├─► _process_one_msg()      （路由 UserMsg → prefill，ExitMsg → 关闭）
#           ├─► _schedule_next_batch()
#           │     ├─► PrefillManager.schedule_next_batch()
#           │     └─► DecodeManager.schedule_next_batch()
#           ├─► _prepare_batch()        （分配缓存，构建 2D 索引）
#           ├─► _forward()              （加载 token → engine.forward → 写入 token）
#           └─► _process_last_data()    （处理完成的请求，发送 DetokenizeMsg）
###############################################################################

from __future__ import annotations

from typing import TYPE_CHECKING, List, NamedTuple, NoReturn, Set, Tuple, TypeAlias

import torch
import torch.nn.functional as F
from minisgl.core import Batch, Req
from minisgl.env import ENV
from minisgl.message import (
    BaseBackendMsg,
    BatchBackendMsg,
    BatchTokenizerMsg,
    DetokenizeMsg,
    ExitMsg,
    UserMsg,
)
from minisgl.utils import init_logger
from transformers import AutoTokenizer

from .cache import CacheManager
from .config import SchedulerConfig
from .decode import DecodeManager
from .io import SchedulerIOMixin
from .prefill import ChunkedReq, PrefillManager
from .table import TableManager

if TYPE_CHECKING:
    from minisgl.engine import BatchSamplingArgs, ForwardOutput


logger = init_logger(__name__)


# ---------------------------------------------------------------------------
# 辅助函数：token_pool 张量的 2D-to-1D 索引展平。
#
# token_pool 是形状为 (max_running_req, max_seq_len) 的 2D 张量。
# 每个请求拥有一行（由 table_idx 标识）。此函数为任意 (row, col_range) 切片
# 收集平坦的 1D 索引，以便在 token_pool.view(-1) 上使用高级索引。
# ---------------------------------------------------------------------------


def _make_2d_indices(table_2d: torch.Tensor, ranges: List[Tuple[int, int, int]]) -> torch.Tensor:
    """
    返回给定 2D 表和范围对应的 1D 索引。

    示例：2D 表 (3, 4) 的底层索引为：
        [[ 0,  1,  2,  3],
         [ 4,  5,  6,  7],
         [ 8,  9, 10, 11]]
    对于范围 [(0, 1, 3), (2, 0, 2)]，返回的索引为 [1, 2, 8, 9]。

    Args:
        table_2d (torch.Tensor): 2D 表张量。
        ranges (List[Tuple[int, int, int]]): 元组列表 (entry, begin, end)，
            其中 `entry` 是 2D 表中的行索引，`begin` 和 `end` 指定
            要包含的列索引范围。
    Returns:
        torch.Tensor: 1D 索引张量。
    """
    assert table_2d.dim() == 2 and table_2d.is_contiguous()
    STRIDE = table_2d.stride(0)
    needed_size = sum(end - begin for _, begin, end in ranges)
    indices_host = torch.empty(needed_size, dtype=torch.int32, pin_memory=True)
    offset = 0
    for entry, begin, end in ranges:
        length = end - begin
        offset += length
        torch.arange(
            begin + entry * STRIDE,
            end + entry * STRIDE,
            dtype=torch.int32,
            out=indices_host[offset - length : offset],
        )
    return indices_host.to(table_2d.device, non_blocking=True)


# ---------------------------------------------------------------------------
# 重叠调度的数据结构
#
# ForwardInput 封装了引擎进行一次前向传播所需的所有内容。
# 它在调度器的辅助 CUDA 流上准备，然后交给引擎流执行。
#
# ForwardData 是执行后返回的 (ForwardInput, ForwardOutput) 对。
# 它在循环迭代之间传递，使批次 N 的后处理与批次 N+1 的前向传播重叠。
# ---------------------------------------------------------------------------


# 用于重叠调度，还需要缓存一些其他数据以避免非法内存访问
class ForwardInput(NamedTuple):
    batch: Batch  # 已调度的请求批次
    sample_args: BatchSamplingArgs  # 采样配置（top-k、温度等）
    load_indices: torch.Tensor  # 用于从 token_pool 加载输入 id 的 1D 索引
    write_indices: torch.Tensor  # 用于向 token_pool 写入输出 token 的 1D 索引


ForwardData: TypeAlias = "Tuple[ForwardInput, ForwardOutput]"


# ---------------------------------------------------------------------------
# Scheduler — 主编排器
#
# 继承 SchedulerIOMixin 以实现 ZMQ I/O（receive_msg / send_result）。
# 拥有推理引擎和所有子管理器。
# ---------------------------------------------------------------------------


class Scheduler(SchedulerIOMixin):
    def __init__(self, config: SchedulerConfig):
        from minisgl.engine import Engine

        # 创建推理引擎（加载模型、设置 attention 后端等）
        self.engine = Engine(config)
        # 初始化 I/O mixin（设置与 tokenizer 通信的 ZMQ socket）
        super().__init__(config, self.engine.tp_cpu_group)

        # ------------------------------------------------------------------
        # 重叠调度的 CUDA 流设置
        # self.stream             — 元数据 / 索引准备的辅助流
        # self.engine.stream      — 主计算流（模型前向）
        # engine_stream_ctx       — 切换到引擎流的上下文管理器
        # ------------------------------------------------------------------
        self.device = self.engine.device
        self.stream = torch.cuda.Stream(device=self.device)
        self.engine_stream_ctx = torch.cuda.stream(self.engine.stream)
        torch.cuda.set_stream(self.stream)

        # ------------------------------------------------------------------
        # 子管理器
        #   TableManager  — 在 page_table 中分配/释放请求槽位
        #   CacheManager  — 管理物理 KV-cache 页 + prefix 缓存
        #   DecodeManager — 跟踪正在执行的 decode 请求
        #   PrefillManager — 为 prefill 批处理新请求
        # ------------------------------------------------------------------
        self.table_manager = TableManager(config.max_running_req, self.engine.page_table)
        self.cache_manager = CacheManager(self.device, self.engine.num_pages, config.cache_type)
        self.decode_manager = DecodeManager()
        self.prefill_manager = PrefillManager(
            self.cache_manager, self.table_manager, self.decode_manager
        )

        # ------------------------------------------------------------------
        # 高频访问字段（缓存以加速热路径）
        # ------------------------------------------------------------------
        self.tp_info = config.tp_info
        self.finished_reqs: Set[Req] = set()
        self.tokenizer = AutoTokenizer.from_pretrained(config.model_path)
        self.eos_token_id = self.tokenizer.eos_token_id
        self.page_table = self.engine.page_table
        self.token_pool = self.table_manager.token_pool
        self.prefill_budget = config.max_extend_tokens

    # ------------------------------------------------------------------
    # 后处理：处理上一批次中已完成的请求
    #
    # 在每次循环迭代的末尾调用，处理上一次迭代前向传播的结果。
    #
    # 步骤：
    #   1. 同步 GPU→CPU 的已采样 token 拷贝。
    #   2. 对每个请求：追加 token，检查 EOS / 最大序列长度。
    #   3. 构建 DetokenizeMsg 的 BatchTokenizerMsg 并发送。
    #   4. 释放已完成且不在 ongoing_data 中的请求的表槽位和缓存页。
    # ------------------------------------------------------------------
    def _process_last_data(
        self, last_data: ForwardData | None, ongoing_data: ForwardData | None
    ) -> None:
        if last_data is None:
            return
        batch, (_, next_tokens_cpu, copy_done) = last_data[0].batch, last_data[1]
        copy_done.synchronize()
        reply = BatchTokenizerMsg(data=[])

        max_seq_len = self.engine.max_seq_len
        for i, req in enumerate(batch.reqs):
            if req in self.finished_reqs or isinstance(req, ChunkedReq):
                continue

            next_token_id = next_tokens_cpu[i]
            req.append_host(next_token_id.unsqueeze(0))
            next_token = int(next_token_id.item())
            finished = req.remain_len <= 0
            if not req.sampling_params.ignore_eos:
                finished |= next_token == self.eos_token_id
            if req.device_len >= max_seq_len - 1:
                finished = True
                logger.warning_rank0(f"Request {req.uid} reached {max_seq_len = }, dropped.")
            reply.data.append(DetokenizeMsg(uid=req.uid, next_token=next_token, finished=finished))

            # 如果请求已完成且不在执行中则释放资源
            if finished:
                self.finished_reqs.add(req)
                self.decode_manager.remove_req(req)
                logger.debug_rank0("Request %s is finished", req)

        # 释放已完成但不在执行中的请求的资源
        ongoing_reqs = ongoing_data[0].batch.reqs if ongoing_data else []
        for req in self.finished_reqs.difference(ongoing_reqs):
            self.table_manager.free(req.table_idx)
            self.cache_manager.free_and_cache_finished_req(
                req.cache_handle,
                req.input_ids[: req.cached_len],
                self.page_table[req.table_idx, : req.cached_len],
            )

        # 仅保留执行中请求在 finished 集合中
        self.finished_reqs.intersection_update(ongoing_reqs)
        self.send_result(reply)

    # ------------------------------------------------------------------
    # 消息路由器
    #
    # 分发来自 tokenizer 的传入消息：
    #   BatchBackendMsg → 递归处理每个子消息
    #   ExitMsg         → 抛出 KeyboardInterrupt（触发关闭）
    #   UserMsg         → 验证长度，截断 max_tokens，加入 prefill 队列
    # ------------------------------------------------------------------
    def _process_one_msg(self, msg: BaseBackendMsg) -> None:
        if isinstance(msg, BatchBackendMsg):
            for msg in msg.data:
                self._process_one_msg(msg)
        elif isinstance(msg, ExitMsg):
            raise KeyboardInterrupt
        elif isinstance(msg, UserMsg):
            logger.debug_rank0("Received user msg: %s", msg)
            input_len, max_seq_len = len(msg.input_ids), self.engine.max_seq_len
            if input_len >= max_seq_len:
                return logger.warning_rank0(
                    f"Input sequence len {input_len} exceeds {max_seq_len}, "
                    f"request {msg.uid} is dropped."
                )
            max_output_len = max_seq_len - input_len
            if msg.sampling_params.max_tokens > max_output_len:
                msg.sampling_params.max_tokens = max_output_len
                logger.warning_rank0(
                    f"Adjust max_tokens to {max_output_len} for request {msg.uid}."
                )
            self.prefill_manager.add_one_req(msg)
        else:
            logger.error(f"Unknown message type: {type(msg)}")
            raise NotImplementedError

    # ------------------------------------------------------------------
    # 批次准备
    #
    # 将原始 Batch 转换为引擎可用的 ForwardInput：
    #   1. 通过 CacheManager.allocate() 分配新的 KV-cache 页。
    #   2. 如果图运行器需要固定大小批次则进行填充。
    #   3. 构建 2D 索引张量，用于从 token_pool 加载输入 token ID
    #      并写回输出 token。
    #   4. 将分配的页索引写入 page_table（原地操作）。
    #   5. 准备 attention 元数据和采样参数。
    # ------------------------------------------------------------------
    def _prepare_batch(self, batch: Batch) -> ForwardInput:
        needed_size = sum(r.extend_len for r in batch.reqs)
        batch.out_loc = self.cache_manager.allocate(needed_size)
        # NOTE: 如果需要则填充批次
        if padding_size := self.engine.graph_runner.pad_batch(batch):
            batch.out_loc = F.pad(batch.out_loc, (0, padding_size), value=self.engine.dummy_page)
        # NOTE: 准备用于加载和写入 token id 的 2D 索引
        load_indices = _make_2d_indices(
            self.token_pool, [(r.table_idx, r.cached_len, r.device_len) for r in batch.padded_reqs]
        )
        write_indices = _make_2d_indices(
            self.token_pool, [(r.table_idx, r.device_len, r.device_len + 1) for r in batch.reqs]
        )
        # NOTE: 在 `prepare_metadata` 之前将 out_loc 写入 page_table
        self.page_table.view(-1)[load_indices] = batch.out_loc
        self.engine.attn_backend.prepare_metadata(batch)
        return ForwardInput(
            batch=batch,
            sample_args=self.engine.sampler.prepare(batch),
            load_indices=load_indices,
            write_indices=write_indices,
        )

    # ------------------------------------------------------------------
    # 调度：选择下一个要运行的批次
    #
    # 策略：prefill 优先（新请求优先于 decode）。
    # 返回完全准备好的 ForwardInput，若无任务则返回 None。
    # ------------------------------------------------------------------
    def _schedule_next_batch(self) -> ForwardInput | None:
        # TODO: 支持其他策略：例如 DECODE 优先
        batch = (
            self.prefill_manager.schedule_next_batch(self.prefill_budget)
            or self.decode_manager.schedule_next_batch()
        )
        return self._prepare_batch(batch) if batch else None

    # ------------------------------------------------------------------
    # Token I/O 辅助方法 — 使用预计算的 2D 索引张量
    # 从 token_pool 读取/写入 token ID。
    # ------------------------------------------------------------------
    def _load_token_ids(self, input: ForwardInput) -> None:
        input.batch.input_ids = self.token_pool.view(-1)[input.load_indices]

    def _write_token_ids(self, input: ForwardInput, output: ForwardOutput) -> None:
        self.token_pool.view(-1)[input.write_indices] = output.next_tokens_gpu

    # ------------------------------------------------------------------
    # 前向传播：加载 token → 运行引擎 → 写入 token → 注册 decode
    # ------------------------------------------------------------------
    def _forward(self, forward_input: ForwardInput) -> ForwardOutput:
        self._load_token_ids(forward_input)
        batch, sample_args = forward_input.batch, forward_input.sample_args
        forward_output = self.engine.forward_batch(batch, sample_args)
        self._write_token_ids(forward_input, forward_output)
        self.decode_manager.add_reqs(forward_input.batch.reqs)
        return forward_output

    def run_when_idle(self) -> None:
        """调度器空闲时调用，执行后台任务。"""
        logger.info_rank0("Scheduler is idle, waiting for new reqs...")
        self.cache_manager.check_integrity()

    # ------------------------------------------------------------------
    # 重叠循环 — 优化的主循环模式
    #
    # 将批次 N 的 GPU 前向与批次 N-1 的后处理重叠。
    # 使用两个 CUDA 流：
    #   self.stream        — 调度器元数据准备（并发运行）
    #   engine.stream      — 模型前向传播
    #
    # 每次迭代的序列：
    #   1. 接收并路由消息（若无任务则可能阻塞）。
    #   2. 在引擎流上调度 + 前向下一批次。
    #   3. 后处理 last_data 结果（在调度器流上运行，
    #      与下一次迭代的步骤 2 并发）。
    # ------------------------------------------------------------------
    def overlap_loop(self, last_data: ForwardData | None) -> ForwardData | None:
        """
        重叠调度和执行的主循环。

        将当前批次的执行与上一批次结果的处理重叠，
        有效隐藏 CPU 延迟并提高 GPU 利用率。
        """
        blocking = not (
            last_data  # 如果有待处理的批次则不阻塞
            or self.prefill_manager.runnable
            or self.decode_manager.runnable
        )
        for msg in self.receive_msg(blocking=blocking):
            self._process_one_msg(msg)

        forward_input = self._schedule_next_batch()
        ongoing_data = None
        if forward_input is not None:
            with self.engine_stream_ctx:  # run the batch in the engine's stream
                self.engine.stream.wait_stream(self.stream)
                ongoing_data = (forward_input, self._forward(forward_input))

        self._process_last_data(last_data, ongoing_data)
        return ongoing_data

    # ------------------------------------------------------------------
    # 普通循环 — 简单顺序模式（无重叠）
    #
    # 每次迭代：接收 → 调度 → 前向 → 后处理。
    # 更易调试；在设置 DISABLE_OVERLAP_SCHEDULING 时使用。
    # ------------------------------------------------------------------
    def normal_loop(self) -> None:
        blocking = not (self.prefill_manager.runnable or self.decode_manager.runnable)
        for msg in self.receive_msg(blocking=blocking):
            self._process_one_msg(msg)

        forward_input = self._schedule_next_batch()
        ongoing_data = None
        if forward_input is not None:
            ongoing_data = (forward_input, self._forward(forward_input))

        self._process_last_data(ongoing_data, None)

    # ------------------------------------------------------------------
    # 入口点 — 从 server/launch.py 调用
    #
    # 运行无限调度循环。正常情况下永不返回；
    # KeyboardInterrupt（来自 ExitMsg）触发 shutdown()。
    # ------------------------------------------------------------------
    @torch.inference_mode()
    def run_forever(self) -> NoReturn:
        if ENV.DISABLE_OVERLAP_SCHEDULING:
            with self.engine_stream_ctx:
                self.engine.stream.wait_stream(self.stream)
                while True:
                    self.normal_loop()
        else:
            assert torch.cuda.current_stream() == self.stream
            data = None
            while True:
                data = self.overlap_loop(data)

    # ------------------------------------------------------------------
    # 优雅关闭：同步 GPU，同步所有 TP rank，关闭引擎。
    # ------------------------------------------------------------------
    def shutdown(self) -> None:
        torch.cuda.synchronize(self.device)
        self.sync_all_ranks()
        self.engine.shutdown()
