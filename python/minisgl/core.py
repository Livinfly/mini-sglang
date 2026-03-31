# =============================================================================
# core.py — Central Data Structures
# =============================================================================
# This file defines the fundamental data types used throughout Mini-SGLang.
# Almost every module depends on these types: Req, Batch, Context, SamplingParams.
#
# Data Flow:
#   server → tokenizer → scheduler → engine → models
#                              │
#                         uses Req, Batch, Context
#
# Key Relationships:
#   - Req: Represents a single inference request (input tokens, KV cache state)
#   - Batch: Groups multiple Req objects for parallel processing
#   - Context: Global inference context holding the attention backend and current batch
#   - SamplingParams: Controls token generation (temperature, top_k, top_p)
#
# The Context uses a context manager pattern to safely manage batch state
# during forward passes. See scheduler/scheduler.py for how batches flow
# through the system.
# =============================================================================

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, List, Literal

import torch

# TYPE_CHECKING imports are only used for type annotations, not at runtime.
# This avoids circular imports: attention/ and kvcache/ import from core.py,
# so core.py only references them under TYPE_CHECKING.
if TYPE_CHECKING:
    from minisgl.attention import BaseAttnBackend, BaseAttnMetadata
    from minisgl.kvcache import BaseCacheHandle


# =============================================================================
# SamplingParams — Token Generation Configuration
# =============================================================================
# Controls how tokens are selected from the model's output logits.
# Used by engine/sample.py (Sampler) during the decoding phase.
#
# - temperature=0 or top_k=1 → greedy decoding (always pick highest probability)
# - temperature>0 → stochastic sampling with temperature scaling
# - top_k: only consider top-k tokens
# - top_p: nucleus sampling threshold
# - ignore_eos: if True, don't stop on EOS token
# - max_tokens: maximum number of tokens to generate
# =============================================================================


@dataclass
class SamplingParams:
    temperature: float = 0.0
    top_k: int = -1
    top_p: float = 1.0
    ignore_eos: bool = False
    max_tokens: int = 1024

    @property
    def is_greedy(self) -> bool:
        return (self.temperature <= 0.0 or self.top_k == 1) and self.top_p == 1.0


# =============================================================================
# Req — Single Inference Request
# =============================================================================
# Represents one request in the inference pipeline. Tracks the full lifecycle:
#   1. Created by scheduler/prefill.py when a UserMsg arrives
#   2. KV cache allocated via cache_handle (from kvcache/)
#   3. Tokens generated one-by-one during decode phase
#   4. Released when finished (max_tokens reached or EOS)
#
# Key Fields:
#   - input_ids: CPU tensor of all tokens (prompt + generated so far)
#   - table_idx: Index into the page_table (maps tokens → cache pages)
#   - cached_len: Number of tokens already in KV cache
#   - device_len: Total tokens on device (input_ids length)
#   - max_device_len: Maximum tokens (input + max output)
#   - output_len: Requested output length
#   - cache_handle: Opaque handle to KV cache pages (from kvcache/)
#
# Key Properties:
#   - extend_len = device_len - cached_len (tokens to process this iteration)
#   - remain_len = max_device_len - device_len (tokens left to generate)
#
# Callers:
#   - scheduler/prefill.py: PrefillManager creates Req objects
#   - scheduler/decode.py: DecodeManager schedules decode batches
#   - scheduler/scheduler.py: Scheduler manages request lifecycle
# =============================================================================


@dataclass(eq=False)
class Req:
    input_ids: torch.Tensor  # cpu tensor
    table_idx: int
    cached_len: int
    output_len: int
    uid: int
    sampling_params: SamplingParams
    cache_handle: BaseCacheHandle

    def __post_init__(self) -> None:
        assert self.input_ids.is_cpu
        self.device_len = len(self.input_ids)
        self.max_device_len = len(self.input_ids) + self.output_len
        assert 0 <= self.cached_len < self.device_len <= self.max_device_len

    @property
    def remain_len(self) -> int:
        return self.max_device_len - self.device_len

    @property
    def extend_len(self) -> int:
        return self.device_len - self.cached_len

    def complete_one(self) -> None:
        self.cached_len = self.device_len
        self.device_len += 1

    def append_host(self, next_token: torch.Tensor) -> None:
        self.input_ids = torch.cat([self.input_ids, next_token])

    def can_decode(self) -> bool:
        return self.remain_len > 0

    def __repr__(self) -> str:
        return (
            f"{type(self)}(table_idx={self.table_idx}, "
            f"cached_len={self.cached_len}, device_len={self.device_len}, "
            f"max_device_len={self.max_device_len})"
        )


# =============================================================================
# Batch — Group of Requests for Parallel Processing
# =============================================================================
# A Batch groups multiple Req objects to be processed together in one
# forward pass. The scheduler creates batches and passes them to the engine.
#
# Two phases:
#   - "prefill": Process all prompt tokens at once (compute-heavy)
#   - "decode": Generate one token per request (memory-bound)
#
# Fields set by scheduler (not in __init__):
#   - input_ids: Flattened token IDs for the batch (GPU tensor)
#   - out_loc: Output locations in KV cache (GPU tensor)
#   - padded_reqs: May include dummy requests for CUDA graph batching
#   - attn_metadata: Set by attention backend in prepare_metadata()
#
# Callers:
#   - scheduler/scheduler.py: Creates batches, calls engine.forward_batch()
#   - engine/engine.py: Receives batches, runs model forward
#   - attention/: prepare_metadata() populates attn_metadata
# =============================================================================


@dataclass
class Batch:
    reqs: List[Req]
    phase: Literal["prefill", "decode"]
    # these fields should be set by scheduler
    input_ids: torch.Tensor = field(init=False)
    out_loc: torch.Tensor = field(init=False)
    padded_reqs: List[Req] = field(init=False)  # may contain some dummy reqs for padding
    # this field should be set by attention backend
    attn_metadata: BaseAttnMetadata = field(init=False)

    @property
    def is_prefill(self) -> bool:
        return self.phase == "prefill"

    @property
    def is_decode(self) -> bool:
        return self.phase == "decode"

    @property
    def size(self) -> int:
        return len(self.reqs)

    @property
    def padded_size(self) -> int:
        return len(self.padded_reqs)


# =============================================================================
# Context — Global Inference Context
# =============================================================================
# Holds shared state for inference: page_size, attention backend, current batch.
# Created once during engine initialization and passed through the model layers.
#
# The forward_batch() context manager ensures the current batch is only
# available during an active forward pass, preventing stale batch references.
#
# Usage in model forward pass:
#   ctx = get_global_ctx()
#   with ctx.forward_batch(batch):
#       # layers can access ctx.batch to get attention metadata
#       output = model(input_ids, batch, ctx)
#
# See:
#   - engine/engine.py: Creates and sets the global context
#   - layers/attention.py: Uses ctx.batch for attention computation
#   - models/: All model forward passes receive ctx as parameter
# =============================================================================


@dataclass
class Context:
    page_size: int
    attn_backend: BaseAttnBackend
    _batch: Batch | None = field(default=None, init=False)

    @property
    def batch(self) -> Batch:
        assert self._batch is not None, "No active batch in context"
        return self._batch

    @contextmanager
    def forward_batch(self, batch: Batch):
        assert self._batch is None, "Nested forward_batch is not allowed"
        try:
            self._batch = batch
            yield
        finally:
            self._batch = None


# =============================================================================
# Global Context Management
# =============================================================================
# The global context is a process-wide singleton set once during engine init.
# It allows layers to access the current batch and attention backend without
# threading the context through every function call.
#
# Set by: engine/engine.py during Engine.__init__()
# Used by: layers/attention.py, layers/linear.py, models/*/
# =============================================================================

_GLOBAL_CTX: Context | None = None


def set_global_ctx(ctx: Context):
    global _GLOBAL_CTX
    assert _GLOBAL_CTX is None, "Global context is already set"
    _GLOBAL_CTX = ctx


def get_global_ctx() -> Context:
    assert _GLOBAL_CTX is not None, "Global context is not set"
    return _GLOBAL_CTX
