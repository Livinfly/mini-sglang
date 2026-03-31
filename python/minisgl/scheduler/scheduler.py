###############################################################################
# scheduler.py — Core Scheduler (main orchestration loop)
#
# This is the central file of the scheduler subsystem.  The Scheduler class
# owns the inference engine, all sub-managers (cache, table, prefill, decode),
# and the main scheduling loop that ties everything together.
#
# Architecture overview:
#
#   ┌──────────┐  UserMsg   ┌───────────┐  ZMQ   ┌───────────┐
#   │ Tokenizer ├──────────►│ Scheduler  │───────►│Detokenizer│
#   └──────────┘            │            │        └───────────┘
#                           │  ┌───────┐ │
#                           │  │Engine │ │   (runs model forward pass)
#                           │  └───────┘ │
#                           │  ┌───────┐ │
#                           │  │Cache  │ │   (prefix cache / page allocator)
#                           │  │Table  │ │   (page_table + token_pool)
#                           │  │Prefill│ │   (new request batching)
#                           │  │Decode │ │   (in-flight decode batching)
#                           │  └───────┘ │
#                           └───────────┘
#
# Inheritance:
#   Scheduler(SchedulerIOMixin)
#       SchedulerIOMixin provides ZMQ receive_msg() / send_result().
#
# Main loop (run_forever):
#   Called from server/launch.py in an infinite loop.  Two modes:
#     • normal_loop  — simple sequential: receive → schedule → forward → post-process
#     • overlap_loop — pipelined: overlaps GPU forward of batch N with
#                      post-processing of batch N-1, hiding CPU latency
#
# Key data structures:
#   ForwardInput  — wraps Batch + sampling args + 2D index tensors
#   ForwardData   — (ForwardInput, ForwardOutput) pair for overlap scheduling
#
# Call chain per iteration:
#   run_forever()
#     └─► overlap_loop(last_data) / normal_loop()
#           ├─► receive_msg()           [SchedulerIOMixin]
#           ├─► _process_one_msg()      (route UserMsg → prefill, ExitMsg → shutdown)
#           ├─► _schedule_next_batch()
#           │     ├─► PrefillManager.schedule_next_batch()
#           │     └─► DecodeManager.schedule_next_batch()
#           ├─► _prepare_batch()        (allocate cache, build 2D indices)
#           ├─► _forward()              (load tokens → engine.forward → write tokens)
#           └─► _process_last_data()    (handle finished reqs, send DetokenizeMsg)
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
# Helper: 2D-to-1D index flattening for the token_pool tensor.
#
# token_pool is a 2D tensor of shape (max_running_req, max_seq_len).
# Each request owns one row (identified by table_idx).  This function
# gathers flat 1D indices for arbitrary (row, col_range) slices so we
# can use advanced indexing on token_pool.view(-1).
# ---------------------------------------------------------------------------


def _make_2d_indices(table_2d: torch.Tensor, ranges: List[Tuple[int, int, int]]) -> torch.Tensor:
    """
    Return the 1D indices for the given 2D table and ranges.

    Example: The underlying indices of a 2D table (3, 4) are:
        [[ 0,  1,  2,  3],
         [ 4,  5,  6,  7],
         [ 8,  9, 10, 11]]
    For ranges [(0, 1, 3), (2, 0, 2)], the returned indices are [1, 2, 8, 9].

    Args:
        table_2d (torch.Tensor): The 2D table tensor.
        ranges (List[Tuple[int, int, int]]): A list of tuples (entry, begin, end),
            where `entry` is the row index in the 2D table, and `begin` and `end`
            specify the range of column indices to include.
    Returns:
        torch.Tensor: A 1D tensor of indices.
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
# Data structures for overlap scheduling
#
# ForwardInput bundles everything the engine needs for one forward pass.
# It is prepared on the scheduler's auxiliary CUDA stream and then handed
# to the engine stream for execution.
#
# ForwardData is the (ForwardInput, ForwardOutput) pair returned after
# execution.  It is carried across loop iterations so that batch N's
# post-processing overlaps with batch N+1's forward pass.
# ---------------------------------------------------------------------------


# For overlap scheduling, we also need to cache some other data to avoid IMA
class ForwardInput(NamedTuple):
    batch: Batch  # the scheduled batch of requests
    sample_args: BatchSamplingArgs  # sampling configuration (top-k, temp, etc.)
    load_indices: torch.Tensor  # 1D indices into token_pool for loading input ids
    write_indices: torch.Tensor  # 1D indices into token_pool for writing output token


ForwardData: TypeAlias = "Tuple[ForwardInput, ForwardOutput]"


# ---------------------------------------------------------------------------
# Scheduler — the main orchestrator
#
# Inherits SchedulerIOMixin for ZMQ I/O (receive_msg / send_result).
# Owns the inference engine and all sub-managers.
# ---------------------------------------------------------------------------


class Scheduler(SchedulerIOMixin):
    def __init__(self, config: SchedulerConfig):
        from minisgl.engine import Engine

        # Create the inference engine (loads model, sets up attention backend, etc.)
        self.engine = Engine(config)
        # Initialize the I/O mixin (sets up ZMQ sockets for tokenizer communication)
        super().__init__(config, self.engine.tp_cpu_group)

        # ------------------------------------------------------------------
        # CUDA stream setup for overlap scheduling
        # self.stream             — auxiliary stream for metadata / index prep
        # self.engine.stream      — main compute stream (model forward)
        # engine_stream_ctx       — context manager that switches to engine stream
        # ------------------------------------------------------------------
        self.device = self.engine.device
        self.stream = torch.cuda.Stream(device=self.device)
        self.engine_stream_ctx = torch.cuda.stream(self.engine.stream)
        torch.cuda.set_stream(self.stream)

        # ------------------------------------------------------------------
        # Sub-managers
        #   TableManager  — allocates/frees request slots in page_table
        #   CacheManager  — manages physical KV-cache pages + prefix cache
        #   DecodeManager — tracks in-flight decode requests
        #   PrefillManager — batches new requests for prefill
        # ------------------------------------------------------------------
        self.table_manager = TableManager(config.max_running_req, self.engine.page_table)
        self.cache_manager = CacheManager(self.device, self.engine.num_pages, config.cache_type)
        self.decode_manager = DecodeManager()
        self.prefill_manager = PrefillManager(
            self.cache_manager, self.table_manager, self.decode_manager
        )

        # ------------------------------------------------------------------
        # Frequently accessed fields (cached for hot-path speed)
        # ------------------------------------------------------------------
        self.tp_info = config.tp_info
        self.finished_reqs: Set[Req] = set()
        self.tokenizer = AutoTokenizer.from_pretrained(config.model_path)
        self.eos_token_id = self.tokenizer.eos_token_id
        self.page_table = self.engine.page_table
        self.token_pool = self.table_manager.token_pool
        self.prefill_budget = config.max_extend_tokens

    # ------------------------------------------------------------------
    # Post-processing: handle finished requests from the previous batch
    #
    # Called at the END of each loop iteration with the results from
    # the PREVIOUS iteration's forward pass.
    #
    # Steps:
    #   1. Synchronize the GPU→CPU copy of sampled tokens.
    #   2. For each request: append token, check EOS / max-seq-len.
    #   3. Build a BatchTokenizerMsg of DetokenizeMsg and send it.
    #   4. Free table slots + cache pages for finished requests that
    #      are NOT still in-flight (ongoing_data).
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

            # free resources if the req is finished and not ongoing
            if finished:
                self.finished_reqs.add(req)
                self.decode_manager.remove_req(req)
                logger.debug_rank0("Request %s is finished", req)

        # free resources for finished but not ongoing reqs
        ongoing_reqs = ongoing_data[0].batch.reqs if ongoing_data else []
        for req in self.finished_reqs.difference(ongoing_reqs):
            self.table_manager.free(req.table_idx)
            self.cache_manager.free_and_cache_finished_req(
                req.cache_handle,
                req.input_ids[: req.cached_len],
                self.page_table[req.table_idx, : req.cached_len],
            )

        # keep only ongoing reqs in the finished set
        self.finished_reqs.intersection_update(ongoing_reqs)
        self.send_result(reply)

    # ------------------------------------------------------------------
    # Message router
    #
    # Dispatches incoming messages from the tokenizer:
    #   BatchBackendMsg → recurse into each sub-message
    #   ExitMsg         → raise KeyboardInterrupt (triggers shutdown)
    #   UserMsg         → validate length, clamp max_tokens, add to prefill queue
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
    # Batch preparation
    #
    # Transforms a raw Batch into a ForwardInput ready for the engine:
    #   1. Allocate new KV-cache pages via CacheManager.allocate().
    #   2. Pad batch if the graph runner requires fixed-size batches.
    #   3. Build 2D index tensors for loading input token IDs from
    #      token_pool and writing output tokens back.
    #   4. Write allocated page indices into page_table (in-place).
    #   5. Prepare attention metadata and sampling arguments.
    # ------------------------------------------------------------------
    def _prepare_batch(self, batch: Batch) -> ForwardInput:
        needed_size = sum(r.extend_len for r in batch.reqs)
        batch.out_loc = self.cache_manager.allocate(needed_size)
        # NOTE: Pad the batch if needed
        if padding_size := self.engine.graph_runner.pad_batch(batch):
            batch.out_loc = F.pad(batch.out_loc, (0, padding_size), value=self.engine.dummy_page)
        # NOTE: prepare 2d indices for token ids loading and writing
        load_indices = _make_2d_indices(
            self.token_pool, [(r.table_idx, r.cached_len, r.device_len) for r in batch.padded_reqs]
        )
        write_indices = _make_2d_indices(
            self.token_pool, [(r.table_idx, r.device_len, r.device_len + 1) for r in batch.reqs]
        )
        # NOTE: write out_loc to page_table before `prepare_metadata`
        self.page_table.view(-1)[load_indices] = batch.out_loc
        self.engine.attn_backend.prepare_metadata(batch)
        return ForwardInput(
            batch=batch,
            sample_args=self.engine.sampler.prepare(batch),
            load_indices=load_indices,
            write_indices=write_indices,
        )

    # ------------------------------------------------------------------
    # Scheduling: pick the next batch to run
    #
    # Policy: prefill-first (new requests take priority over decode).
    # Returns a fully prepared ForwardInput, or None if nothing to run.
    # ------------------------------------------------------------------
    def _schedule_next_batch(self) -> ForwardInput | None:
        # TODO: support other policies: e.g. DECODE first
        batch = (
            self.prefill_manager.schedule_next_batch(self.prefill_budget)
            or self.decode_manager.schedule_next_batch()
        )
        return self._prepare_batch(batch) if batch else None

    # ------------------------------------------------------------------
    # Token I/O helpers — read/write token IDs from/to the token_pool
    # using the pre-computed 2D index tensors.
    # ------------------------------------------------------------------
    def _load_token_ids(self, input: ForwardInput) -> None:
        input.batch.input_ids = self.token_pool.view(-1)[input.load_indices]

    def _write_token_ids(self, input: ForwardInput, output: ForwardOutput) -> None:
        self.token_pool.view(-1)[input.write_indices] = output.next_tokens_gpu

    # ------------------------------------------------------------------
    # Forward pass: load tokens → run engine → write tokens → register decode
    # ------------------------------------------------------------------
    def _forward(self, forward_input: ForwardInput) -> ForwardOutput:
        self._load_token_ids(forward_input)
        batch, sample_args = forward_input.batch, forward_input.sample_args
        forward_output = self.engine.forward_batch(batch, sample_args)
        self._write_token_ids(forward_input, forward_output)
        self.decode_manager.add_reqs(forward_input.batch.reqs)
        return forward_output

    def run_when_idle(self) -> None:
        """Called when the scheduler is idle to perform background tasks."""
        logger.info_rank0("Scheduler is idle, waiting for new reqs...")
        self.cache_manager.check_integrity()

    # ------------------------------------------------------------------
    # Overlap loop — the optimized main-loop mode
    #
    # Overlaps GPU forward of batch N with post-processing of batch N-1.
    # Uses two CUDA streams:
    #   self.stream        — scheduler metadata prep (runs concurrently)
    #   engine.stream      — model forward pass
    #
    # Sequence per iteration:
    #   1. Receive & route messages (may block if nothing to do).
    #   2. Schedule + forward the next batch on engine stream.
    #   3. Post-process last_data results (runs on scheduler stream,
    #      concurrent with step 2 on the next iteration).
    # ------------------------------------------------------------------
    def overlap_loop(self, last_data: ForwardData | None) -> ForwardData | None:
        """
        The main loop of overlapping scheduling and execution.

        It will overlap the execution of current batch and processing of last batch's results,
        which can effectively hide CPU latency and improve GPU utilization.
        """
        blocking = not (
            last_data  # don't block if we have a batch to be processed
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
    # Normal loop — simple sequential mode (no overlap)
    #
    # Each iteration: receive → schedule → forward → post-process.
    # Easier to debug; used when DISABLE_OVERLAP_SCHEDULING is set.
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
    # Entry point — called from server/launch.py
    #
    # Runs an infinite scheduling loop.  Never returns normally;
    # KeyboardInterrupt (from ExitMsg) triggers shutdown().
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
    # Graceful shutdown: sync GPU, sync all TP ranks, shut down engine.
    # ------------------------------------------------------------------
    def shutdown(self) -> None:
        torch.cuda.synchronize(self.device)
        self.sync_all_ranks()
        self.engine.shutdown()
