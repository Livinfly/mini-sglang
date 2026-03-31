# =============================================================================
# benchmark/client.py — 兼容 OpenAI API 的在线基准测试客户端
#
# 职责：
#   提供完整的在线 LLM 推理性能基准测试框架：
#   - benchmark_one(): 单请求流式基准测试，测量 TTFT (首 token 延迟) 和逐 token 时间
#   - benchmark_one_batch(): 批量并发请求基准测试
#   - benchmark_trace(): 基于时间戳的请求轨迹回放，模拟真实负载
#   - process_benchmark_results(): 统计分析 TTFT / TPOT / E2E / 吞吐量
#   - read_qwen_trace() / read_mooncake_trace(): 加载真实请求轨迹数据
#   - generate_prompt(): 使用 tokenizer 生成指定长度的随机 prompt
#
# 协议：兼容 OpenAI Chat Completions API (streaming mode)
# =============================================================================
from __future__ import annotations

import asyncio
import random
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Dict, List, Tuple, overload

from minisgl.utils import UNSET, Unset, init_logger
from openai import AsyncOpenAI as OpenAI
from pydantic import BaseModel
from tqdm.asyncio import tqdm

logger = init_logger(__name__)


# =============================================================================
# 数据结构定义
# =============================================================================


@dataclass(frozen=True)
class BenchmarkTrace:
    # 单条基准测试请求轨迹
    # 代表一条带有时间戳的请求，用于轨迹回放模式
    # timestamp: 请求发起时间戳 (秒)
    # message: 请求消息内容 (prompt 文本)
    # output_length: 期望输出 token 数
    # input_length: 输入 token 数 (可选，用于精确统计)
    timestamp: float
    message: str  # unit (second)
    output_length: int  # output length in tokens
    input_length: int | None = None  # input length in tokens, optional


@dataclass(frozen=True)
class BenchOneResult:
    # 单条请求的基准测试结果
    # tics: 逐 token 时间戳列表，tics[i] 是第 i 个 token 的到达时间
    # input_len: 输入 token 数
    # output_len: 输出 token 数
    tics: List[float]
    input_len: int
    output_len: int

    def as_json(self) -> List[float]:
        # 序列化为 JSON 兼容格式：[input_len, output_len, tics...]
        return [self.input_len, self.output_len] + self.tics

    @staticmethod
    def from_json(raw: List[float]) -> BenchOneResult:
        # check raw[0] and raw[1] are integers
        assert raw[0].is_integer() and raw[1].is_integer()
        return BenchOneResult(tics=raw[2:], input_len=int(raw[0]), output_len=int(raw[1]))


@dataclass(frozen=True)
class RawResult:
    # 单条请求的原始测试结果
    # input_len: 输入 token 数 (可能为 None)
    # output_len: 输出 token 数
    # message: 请求消息内容
    # tics: 逐 token 时间戳列表
    input_len: int | None
    output_len: int
    message: str
    tics: List[float]


@dataclass
class Counter:
    # 并发请求计数器，支持历史最大值追踪
    # 用于监控在飞请求数和排队请求数
    # current: 当前计数值
    # history_max: 历史最大值
    current: int = 0
    history_max: int = 0

    def inc(self, n=1):
        # 增加计数并更新历史最大值
        self.current += n
        self.history_max = max(self.history_max, self.current)

    def dec(self, n=1):
        # 减少计数，断言不会变为负数
        self.current -= n
        assert self.current >= 0


@dataclass
class Console:
    # 基准测试进度控制台，管理多个 tqdm 进度条
    # 提供 4 个进度条维度：
    #   - Requests sent: 已发送请求数
    #   - Requests done: 已完成请求数
    #   - Prefill token: 已处理的 prefill token 数
    #   - Decode token: 已生成的 decode token 数
    # 同时追踪 in-flight 请求和排队请求的最大值
    input_pbar: tqdm
    output_pbar: tqdm
    prefill_pbar: tqdm
    decode_pbar: tqdm
    disabled: bool
    inflight_counter: Counter = field(default_factory=Counter)
    queue_counter: Counter = field(default_factory=Counter)

    def update_input(self, n=1):
        # 更新输入进度条和计数器（请求发出时调用）
        self.input_pbar.update(n)
        self.input_pbar.refresh()
        self.inflight_counter.inc(n)
        self.queue_counter.inc(n)

    def update_output(self, n=1):
        # 更新输出进度条和计数器（请求完成时调用）
        self.output_pbar.update(n)
        self.output_pbar.refresh()
        self.inflight_counter.dec(n)

    def update_prefill(self, n=1):
        # 更新 prefill 进度条（首 token 到达时调用）
        self.prefill_pbar.update(n)
        self.prefill_pbar.refresh()
        self.queue_counter.dec(n)

    def update_decode(self, n=1):
        # 更新 decode 进度条（后续 token 到达时调用）
        self.decode_pbar.update(n)

    @contextmanager
    def inflight(self, n=1):
        # 在飞请求上下文管理器：进入时增加计数，退出时减少计数
        self.update_input(n)
        yield
        self.update_output(n)

    @contextmanager
    def log_stats(self):
        # 统计日志上下文管理器：退出时关闭进度条并输出最大并发/排队统计
        yield
        self.input_pbar.close()
        self.output_pbar.close()
        self.prefill_pbar.close()
        self.decode_pbar.close()
        if not self.disabled:
            max_inflight = self.inflight_counter.history_max
            max_queue = self.queue_counter.history_max
            logger.info(f"Max inflight requests: {max_inflight}, Max queued requests: {max_queue}")


@dataclass(frozen=True)
class BenchmarkResult:
    # 基准测试汇总结果
    # raw_data: 所有单条请求结果列表
    raw_data: List[BenchOneResult]

    def as_json(self) -> List[List[float]]:
        # 序列化为 JSON 兼容格式
        return [r.as_json() for r in self.raw_data]

    @staticmethod
    def from_json(raw: List[List[float]]) -> BenchmarkResult:
        return BenchmarkResult(raw_data=[BenchOneResult.from_json(r) for r in raw])


# =============================================================================
# 进度条和 Prompt 生成
# =============================================================================


def make_console(num_requests: int, sum_output_length: int, use_pbar: bool = True) -> Console:
    # 创建基准测试进度控制台
    # 根据请求数和总输出 token 数自动调整进度条格式，确保数字对齐美观
    # Args:
    #   num_requests: 总请求数
    #   sum_output_length: 所有请求的输出 token 总数
    #   use_pbar: 是否启用进度条显示
    # Returns: 配置好的 Console 实例
    BAR_FORMAT_0 = (
        "{desc:<10} {percentage:3.0f}%|{bar}|"
        " {n_fmt:>5}/{total_fmt} "
        "[{rate_fmt:>12} {elapsed:>8}/{remaining:<8}]"
    )
    BAR_FORMAT_1 = BAR_FORMAT_0
    n_fmt_align = 5
    prefill_tokens = num_requests
    decode_tokens = sum_output_length - prefill_tokens

    # --- 动态调整进度条数字宽度，确保对齐 ---
    if len(str(decode_tokens)) > n_fmt_align:
        n_fmt_align = len(str(decode_tokens))
        BAR_FORMAT_0 = BAR_FORMAT_0.replace("{n_fmt:>5}", "{n_fmt:>" + str(n_fmt_align) + "}")
        BAR_FORMAT_1 = BAR_FORMAT_0

    if len(str(prefill_tokens)) < len(str(decode_tokens)):
        old_align_str = "{n_fmt:>" + str(n_fmt_align) + "}"
        n_fmt_align += len(str(decode_tokens)) - len(str(prefill_tokens))
        BAR_FORMAT_0 = BAR_FORMAT_0.replace(old_align_str, "{n_fmt:>" + str(n_fmt_align) + "}")

    disabled = not use_pbar

    # --- 创建 4 个进度条 ---
    input_pbar = tqdm(
        total=num_requests,
        desc="Requests sent",
        position=0,
        bar_format=BAR_FORMAT_0,
        disable=disabled,
    )
    output_pbar = tqdm(
        total=num_requests,
        desc="Requests done",
        position=1,
        bar_format=BAR_FORMAT_0,
        disable=disabled,
    )
    prefill_pbar = tqdm(
        total=prefill_tokens,
        desc="Prefill token",
        position=2,
        bar_format=BAR_FORMAT_0,
        disable=disabled,
    )
    decode_pbar = tqdm(
        total=decode_tokens,
        desc="Decode token ",
        position=3,
        bar_format=BAR_FORMAT_1,
        disable=disabled,
    )
    return Console(
        input_pbar=input_pbar,
        output_pbar=output_pbar,
        prefill_pbar=prefill_pbar,
        decode_pbar=decode_pbar,
        disabled=disabled,
    )


def generate_prompt(tokenizer: Any, n: int) -> str:
    """Generate a prompt of approximately `n` tokens using the provided tokenizer."""
    # 生成指定 token 数量的随机 prompt
    # 通过迭代编码/解码循环逼近目标长度，最多尝试 64 次
    vocab_size = tokenizer.vocab_size // 2
    token_ids = [random.randint(0, vocab_size) for _ in range(n - 1)]

    # --- 迭代逼近目标长度 ---
    for _ in range(64):
        prompt = tokenizer.decode(token_ids)
        token_ids = tokenizer.encode(prompt, add_special_tokens=False)
        if len(token_ids) == n:
            return prompt
        if len(token_ids) < n:
            need = n - len(token_ids)
            token_ids.extend([random.randint(0, vocab_size) for _ in range(need)])
        else:
            token_ids = token_ids[:n]

    raise ValueError("Failed to generate a message of the desired length.")


# =============================================================================
# 核心基准测试函数
# =============================================================================


async def benchmark_one(
    client: OpenAI,
    prompt: str,
    output_length: int,
    model: str,
    *,
    pbar: Console | bool = True,
    extra_body: Dict[str, Any] | None = None,
    input_length: int | None = None,  # a hack to force input length
) -> RawResult:
    # 单请求流式基准测试
    # 向 LLM 服务发送一条 Chat Completion 请求 (streaming mode)，
    # 逐 token 记录到达时间戳，用于计算 TTFT 和逐 token 延迟
    # Args:
    #   client: OpenAI 异步客户端
    #   prompt: 输入消息内容
    #   output_length: 最大输出 token 数
    #   model: 模型名称
    #   pbar: 进度控制台，True 创建默认控制台，False 禁用
    #   extra_body: 额外的请求参数 (如 ignore_eos, top_k 等)
    #   input_length: 强制指定输入长度（用于内部测试）
    # Returns: RawResult 包含逐 token 时间戳
    if isinstance(pbar, bool):
        pbar = make_console(1, output_length, use_pbar=pbar)
    with pbar.inflight(1):
        kwargs = {
            "ignore_eos": True,
            "top_k": 1,
        }
        # this is an internal kwargs that might work for our system
        if input_length is not None:
            kwargs["input_length_override"] = input_length
        kwargs.update(extra_body or {})  # can override kwargs

        # --- 发送流式 Chat Completion 请求 ---
        response = await client.chat.completions.create(
            model=model,
            stream=True,
            messages=[
                {
                    "role": "user",
                    "content": prompt,
                },
            ],
            max_tokens=output_length,
            temperature=0.0,
            extra_body=kwargs,
        )

        # --- 逐 token 记录时间戳 ---
        tics = [time.perf_counter()]
        async for _ in response:
            tics.append(time.perf_counter())
            if len(tics) == 2:
                pbar.update_prefill()  # 首 token 到达 = prefill 完成
            elif len(tics) <= output_length + 1:
                pbar.update_decode()  # 后续 token = decode 阶段
        return RawResult(
            input_len=input_length,
            output_len=output_length,
            message=prompt,
            tics=tics,
        )


async def benchmark_one_batch(
    client: OpenAI,
    prompts: List[str],
    output_lengths: List[int] | int,
    model: str,
    *,
    extra_body: Dict[str, Any] | None = None,
    input_lengths: List[int | None] | None = None,
    pbar: Console | bool = True,
) -> List[RawResult]:
    # 批量并发请求基准测试
    # 同时发送多条请求，使用 asyncio.gather 并发执行，
    # 用于测试服务在高并发下的吞吐量
    # Args:
    #   client: OpenAI 异步客户端
    #   prompts: 输入消息列表
    #   output_lengths: 对应的输出长度列表，或统一的标量值
    #   model: 模型名称
    #   extra_body: 额外请求参数
    #   input_lengths: 强制指定的输入长度列表
    #   pbar: 进度控制台
    # Returns: 所有请求的 RawResult 列表
    if isinstance(output_lengths, int):
        output_lengths = [output_lengths] * len(prompts)
    if isinstance(pbar, bool):
        pbar = make_console(len(prompts), sum(output_lengths), use_pbar=pbar)
    if input_lengths is None:
        l: List[int | None] = [None] * len(prompts)
        input_lengths = l  # work-around for typing bug

    # --- 创建并发任务列表 ---
    tasks = [
        benchmark_one(
            client=client,
            prompt=prompt,
            output_length=output_length,
            model=model,
            pbar=pbar,
            extra_body=extra_body,
            input_length=input_length,
        )
        for prompt, output_length, input_length in zip(
            prompts, output_lengths, input_lengths, strict=True
        )
    ]
    with pbar.log_stats():
        return await asyncio.gather(*tasks)


async def benchmark_trace(
    client: OpenAI,
    msgs: List[BenchmarkTrace],
    model: str,
    *,
    pbar: Console | bool = True,
) -> List[RawResult]:
    # 基于时间戳的请求轨迹回放基准测试
    # 按照轨迹中的时间戳调度请求，模拟真实负载模式
    # 每条请求根据其 timestamp 延迟发起，精确复现原始请求到达模式
    # Args:
    #   client: OpenAI 异步客户端
    #   msgs: 请求轨迹列表 (BenchmarkTrace)
    #   model: 模型名称
    #   pbar: 进度控制台
    # Returns: 所有请求的 RawResult 列表
    if isinstance(pbar, bool):
        sum_output_len = sum(msg.output_length for msg in msgs)
        pbar = make_console(len(msgs), sum_output_len, use_pbar=pbar)

    # --- 计算时间偏移量，将轨迹时间映射到实际时间 ---
    start = time.perf_counter()
    offset = min(msg.timestamp for msg in msgs) - 1

    async def benchmark_timed(msg: BenchmarkTrace):
        # 按时间戳延迟发起单条请求
        target = start + msg.timestamp - offset
        await asyncio.sleep(max(0, target - time.perf_counter()))
        return await benchmark_one(
            client, msg.message, msg.output_length, model, pbar=pbar, input_length=msg.input_length
        )

    tasks = [benchmark_timed(msg) for msg in msgs]
    with pbar.log_stats():
        return await asyncio.gather(*tasks)


# =============================================================================
# 结果分析与统计
# =============================================================================


@overload
def process_benchmark_results(raw_data: List[RawResult], tokenizer: Any) -> BenchmarkResult: ...


@overload
def process_benchmark_results(raw_data: List[RawResult]) -> None: ...


def process_benchmark_results(
    raw_data: List[RawResult],
    tokenizer: Any = UNSET,
) -> BenchmarkResult | None:
    # 处理基准测试结果，输出统计摘要
    # 计算并输出以下关键指标：
    #   - TTFT (Time To First Token): 首 token 延迟
    #   - TPOT (Time Per Output Token): 逐 token 平均延迟
    #   - E2E (End-to-End): 端到端总延迟
    #   - Throughput: 吞吐量 (token/s, req/s)
    # 每项指标输出 avg / p50 / p90 / p99 / max 统计
    # Args:
    #   raw_data: 所有请求的原始结果列表
    #   tokenizer: 可选的 tokenizer，提供时返回 BenchmarkResult 用于序列化
    # Returns: 提供 tokenizer 时返回 BenchmarkResult，否则返回 None

    # --- 提取各请求的时间间隔 ---
    accum_times: List[float] = []
    first_times: List[float] = []
    results = [r.tics for r in raw_data]
    for tics in results:
        deltas: List[float] = []
        for i in range(len(tics) - 1):
            diff = tics[i + 1] - tics[i]
            deltas.append(diff)
        first_times.append(deltas[0])  # TTFT
        accum_times.extend(deltas[1:])  # 逐 token 时间

    # --- 计算端到端时间 ---
    e2e_times = [tics[-1] - tics[0] for tics in results]
    first_times.sort()
    accum_times.sort()
    e2e_times.sort()

    def _print_stats(times: List[float], scale: float = 1.0) -> Tuple[float, ...]:
        # 计算统计指标：avg, p50, p90, p99, max
        assert len(times) > 0
        return (
            scale * sum(times) / len(times),  # avg
            scale * times[int(len(times) * 0.5)],  # p50
            scale * times[int(len(times) * 0.9)],  # p90
            scale * times[int(len(times) * 0.99)],  # p99
            scale * max(times),  # max
        )

    def _fmt(x: float) -> str:
        # 根据数值大小选择合适的格式化宽度
        if x >= 1000:
            return f"{int(x):>6}"
        elif x >= 10:
            return f"{x:>6.2f}"
        else:
            return f"{x:>6.4f}"

    # --- 计算各项指标的统计数据 ---
    avg_ttft, p50_ttft, p90_ttft, p99_ttft, max_ttft = _print_stats(first_times, 1000)
    avg_tpot, p50_tpot, p90_tpot, p99_tpot, max_tpot = _print_stats(accum_times, 1000)
    avg_e2e, p50_e2e, p90_e2e, p99_e2e, max_e2e = _print_stats(e2e_times)

    min_time = min(min(r) for r in results)
    max_time = max(max(r) for r in results)
    dur = max_time - min_time
    assert dur > 0, "Duration must be positive"

    num_tokens = sum(len(tic) for tic in results)
    num_requests = len(results)

    # --- 输出统计日志 ---
    logger.info(f"Num requests: #{num_requests}, Num tokens: #{num_tokens}")
    logger.info(
        f"TTFT: {_fmt(avg_ttft)} ms (p50: {_fmt(p50_ttft)} ms, p90: {_fmt(p90_ttft)} ms,"
        f" p99: {_fmt(p99_ttft)} ms, max: {_fmt(max_ttft)} ms)"
    )
    logger.info(
        f"TPOT: {_fmt(avg_tpot)} ms (p50: {_fmt(p50_tpot)} ms, p90: {_fmt(p90_tpot)} ms,"
        f" p99: {_fmt(p99_tpot)} ms, max: {_fmt(max_tpot)} ms)"
    )
    logger.info(
        f"E2E:  {_fmt(avg_e2e) }  s (p50: {_fmt(p50_e2e) }  s, p90: {_fmt(p90_e2e) }  s,"
        f" p99: {_fmt(p99_e2e) }  s, max: {_fmt(max_e2e) }  s)"
    )
    logger.info(f"Duration: {_fmt(dur)} s")
    logger.info(f"Throughput: {_fmt(num_tokens / dur)} token/s, {_fmt(num_requests / dur)} req/s")

    # --- 归一化时间戳并返回结果 ---
    # normalize the time to start from zero
    results = [[r - min_time for r in tics] for tics in results]
    if isinstance(tokenizer, Unset):
        return None

    return BenchmarkResult(
        raw_data=[
            BenchOneResult(
                tics=r.tics,
                input_len=(
                    r.input_len
                    if r.input_len is not None
                    else len(tokenizer.encode(r.message, add_special_tokens=False))
                ),
                output_len=r.output_len,
            )
            for r in raw_data
        ]
    )


# =============================================================================
# 轨迹数据加载
# =============================================================================


def read_qwen_trace(
    file_path: str,
    tokenizer: Any,
    n: int | None = None,
    dummy: bool = False,
) -> List[BenchmarkTrace]:
    # 加载 Qwen 格式的请求轨迹数据
    # 每行一条 JSON 记录，包含 chat_id, timestamp, input_length, output_length 等字段
    # 用于回放真实用户请求模式，评估服务在真实负载下的性能
    # Args:
    #   file_path: 轨迹文件路径 (JSONL 格式)
    #   tokenizer: 用于生成 prompt 的 tokenizer
    #   n: 最多加载的记录数，None 表示全部加载
    #   dummy: 是否使用截取方式复用单条 prompt (加速测试)
    # Returns: BenchmarkTrace 列表
    class JSONInput(BaseModel):
        chat_id: int
        parent_chat_id: int
        timestamp: float
        input_length: int
        output_length: int
        type: str  # unused
        turn: int  # unused
        hash_ids: List[int]  # unused

    # --- 读取并解析轨迹文件 ---
    with open(file_path, "r") as f:
        lines = f.readlines()
        if n is not None:
            lines = lines[:n]
    objs = [JSONInput.model_validate_json(line) for line in lines]

    # --- 生成 prompt：dummy 模式复用单条，否则逐条生成 ---
    if dummy:
        prompt = generate_prompt(tokenizer, max(obj.input_length for obj in objs))
        ids = tokenizer.encode(prompt, add_special_tokens=False)
        _get_prompt = lambda obj: tokenizer.decode(ids[: obj.input_length])
    else:
        _get_prompt = lambda obj: generate_prompt(tokenizer, obj.input_length)

    return [
        BenchmarkTrace(
            timestamp=obj.timestamp,
            message=_get_prompt(obj),
            input_length=obj.input_length,
            output_length=obj.output_length,
        )
        for obj in objs
    ]


def read_mooncake_trace(
    file_path: str,
    tokenizer: Any,
    n: int | None = None,
    dummy: bool = False,
) -> List[BenchmarkTrace]:
    # 加载 Mooncake 格式的请求轨迹数据
    # 每行一条 JSON 记录，timestamp 单位为毫秒（自动转换为秒）
    # 字段比 Qwen 格式更简洁，仅含 timestamp, input_length, output_length, hash_ids
    # Args:
    #   file_path: 轨迹文件路径 (JSONL 格式)
    #   tokenizer: 用于生成 prompt 的 tokenizer
    #   n: 最多加载的记录数
    #   dummy: 是否使用截取方式复用单条 prompt
    # Returns: BenchmarkTrace 列表
    class JSONInput(BaseModel):
        timestamp: int
        input_length: int
        output_length: int
        hash_ids: List[int]  # unused for now

    # --- 读取并解析轨迹文件 ---
    with open(file_path, "r") as f:
        lines = f.readlines()
        if n is not None:
            lines = lines[:n]
    objs = [JSONInput.model_validate_json(line) for line in lines]

    # --- 生成 prompt ---
    if dummy:
        prompt = generate_prompt(tokenizer, max(obj.input_length for obj in objs))
        ids = tokenizer.encode(prompt, add_special_tokens=False)
        _get_prompt = lambda obj: tokenizer.decode(ids[: obj.input_length])
    else:
        _get_prompt = lambda obj: generate_prompt(tokenizer, obj.input_length)

    return [
        BenchmarkTrace(
            timestamp=obj.timestamp / 1000,  # 毫秒转秒
            message=_get_prompt(obj),
            input_length=obj.input_length,
            output_length=obj.output_length,
        )
        for obj in objs
    ]


def scale_traces(
    traces: List[BenchmarkTrace],
    scale: float,
) -> List[BenchmarkTrace]:
    # 缩放轨迹时间戳，调整请求到达速率
    # 将轨迹的时间戳从最小值开始按比例缩放，用于压测时模拟不同 QPS 倍率的负载模式
    # Args:
    #   traces: 原始轨迹列表
    #   scale: 时间缩放因子 (>1 放慢，<1 加速)
    # Returns: 缩放后的 BenchmarkTrace 列表，按时间排序
    min_tic = min(trace.timestamp for trace in traces)
    return sorted(
        [
            BenchmarkTrace(
                timestamp=(trace.timestamp - min_tic) * scale,
                message=trace.message,
                input_length=trace.input_length,
                output_length=trace.output_length,
            )
            for trace in traces
        ],
        key=lambda x: x.timestamp,
    )


async def get_model_name(client: OpenAI) -> str:
    # 从 OpenAI 兼容服务获取可用的模型名称
    # Args:
    #   client: OpenAI 异步客户端
    # Returns: 第一个可用的模型 ID
    # Raises: ValueError - 服务端没有可用模型
    async for model in client.models.list():
        return model.id
    raise ValueError("No models available")
