# =============================================================================
# core.py — 核心数据结构
# =============================================================================
# 本文件定义了 Mini-SGLang 中使用的基本数据类型。
# 几乎所有模块都依赖这些类型：Req, Batch, Context, SamplingParams。
#
# 数据流：
#   server → tokenizer → scheduler → engine → models
#                              │
#                         使用 Req, Batch, Context
#
# 关键关系：
#   - Req: 表示单个推理请求（输入 token，KV cache 状态）
#   - Batch: 将多个 Req 对象分组进行并行处理
#   - Context: 全局推理上下文，持有 attention 后端和当前 batch
#   - SamplingParams: 控制 token 生成（temperature, top_k, top_p）
#
# Context 使用上下文管理器模式，在 forward pass 期间安全管理 batch 状态。
# 参见 scheduler/scheduler.py 了解 batch 如何在系统中流转。
# =============================================================================

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, List, Literal

import torch

# TYPE_CHECKING 导入仅用于类型注解，运行时不使用。
# 这避免了循环导入：attention/ 和 kvcache/ 从 core.py 导入，
# 因此 core.py 只在 TYPE_CHECKING 下引用它们。
if TYPE_CHECKING:
    from minisgl.attention import BaseAttnBackend, BaseAttnMetadata
    from minisgl.kvcache import BaseCacheHandle


# =============================================================================
# SamplingParams — Token 生成配置
# =============================================================================
# 控制如何从模型的输出 logits 中选择 token。
# 在解码阶段由 engine/sample.py (Sampler) 使用。
#
# - temperature=0 或 top_k=1 → 贪心解码（始终选择最高概率）
# - temperature>0 → 带温度缩放的随机采样
# - top_k: 仅考虑 top-k 个 token
# - top_p: nucleus 采样阈值
# - ignore_eos: 如果为 True，不在 EOS token 处停止
# - max_tokens: 要生成的最大 token 数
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
# Req — 单个推理请求
# =============================================================================
# 表示推理流水线中的一个请求。跟踪完整生命周期：
#   1. 当 UserMsg 到达时由 scheduler/prefill.py 创建
#   2. 通过 cache_handle 分配 KV cache（来自 kvcache/）
#   3. 在解码阶段逐个生成 token
#   4. 完成时释放（达到 max_tokens 或 EOS）
#
# 关键字段：
#   - input_ids: 所有 token 的 CPU 张量（prompt + 已生成部分）
#   - table_idx: page_table 中的索引（将 token 映射到 cache 页面）
#   - cached_len: 已在 KV cache 中的 token 数量
#   - device_len: 设备上的 token 总数（input_ids 长度）
#   - max_device_len: 最大 token 数（输入 + 最大输出）
#   - output_len: 请求的输出长度
#   - cache_handle: 到 KV cache 页面的不透明句柄（来自 kvcache/）
#
# 关键属性：
#   - extend_len = device_len - cached_len（本次迭代要处理的 token 数）
#   - remain_len = max_device_len - device_len（剩余要生成的 token 数）
#
# 调用者：
#   - scheduler/prefill.py: PrefillManager 创建 Req 对象
#   - scheduler/decode.py: DecodeManager 调度解码 batch
#   - scheduler/scheduler.py: Scheduler 管理请求生命周期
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
# Batch — 用于并行处理的请求组
# =============================================================================
# 一个 Batch 将多个 Req 对象分组，在一个 forward pass 中一起处理。
# 调度器创建 batch 并将其传递给引擎。
#
# 两个阶段：
#   - "prefill": 一次性处理所有 prompt token（计算密集型）
#   - "decode": 每个请求生成一个 token（内存密集型）
#
# 由调度器设置的字段（不在 __init__ 中）：
#   - input_ids: batch 的扁平化 token ID（GPU 张量）
#   - out_loc: KV cache 中的输出位置（GPU 张量）
#   - padded_reqs: 可能包含用于 CUDA graph batching 的虚拟请求
#   - attn_metadata: 由 attention 后端在 prepare_metadata() 中设置
#
# 调用者：
#   - scheduler/scheduler.py: 创建 batch，调用 engine.forward_batch()
#   - engine/engine.py: 接收 batch，运行模型 forward
#   - attention/: prepare_metadata() 填充 attn_metadata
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
# Context — 全局推理上下文
# =============================================================================
# 持有推理的共享状态：page_size、attention 后端、当前 batch。
# 在引擎初始化期间创建一次，并通过模型层传递。
#
# forward_batch() 上下文管理器确保当前 batch 仅在活动的 forward pass
# 期间可用，防止陈旧的 batch 引用。
#
# 在模型 forward pass 中的用法：
#   ctx = get_global_ctx()
#   with ctx.forward_batch(batch):
#       # 层可以访问 ctx.batch 获取 attention 元数据
#       output = model(input_ids, batch, ctx)
#
# 参见：
#   - engine/engine.py: 创建并设置全局上下文
#   - layers/attention.py: 使用 ctx.batch 进行 attention 计算
#   - models/: 所有模型 forward pass 接收 ctx 作为参数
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
# 全局上下文管理
# =============================================================================
# 全局上下文是一个进程范围的单例，在引擎初始化期间设置一次。
# 它允许层访问当前 batch 和 attention 后端，而无需通过每个函数调用传递上下文。
#
# 设置者：engine/engine.py 在 Engine.__init__() 期间
# 使用者：layers/attention.py, layers/linear.py, models/*/
# =============================================================================

_GLOBAL_CTX: Context | None = None


def set_global_ctx(ctx: Context):
    global _GLOBAL_CTX
    assert _GLOBAL_CTX is None, "Global context is already set"
    _GLOBAL_CTX = ctx


def get_global_ctx() -> Context:
    assert _GLOBAL_CTX is not None, "Global context is not set"
    return _GLOBAL_CTX
