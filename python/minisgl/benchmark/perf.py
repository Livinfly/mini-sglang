# =============================================================================
# benchmark/perf.py — CUDA 内核性能计时与内存带宽基准测试
#
# 职责：
#   - perf_cuda(): CUDA 内核精确计时工具，支持 CUDA Graph 捕获和回放，
#     消除 CPU 开销对计时的干扰，返回平均每次执行时间 (ms)。
#   - compare_memory_kernel_perf(): 内存带宽对比测试，计算 baseline
#     和自定义实现的 GB/s 吞吐量，用于评估内核优化效果。
#
# 使用场景：
#   用于对比不同 CUDA 内核实现的性能，如 fused attention、
#   KV cache 存储、embedding 查找等操作的内存带宽分析。
# =============================================================================
from __future__ import annotations

from typing import Any, Callable, Dict, Tuple

from minisgl.utils import init_logger

logger = init_logger(__name__)


def perf_cuda(
    f: Callable[[], Any],
    *,
    init_stream: bool = True,
    repetitions: int = 10,
    cuda_graph_repetitions: int | None = 10,
) -> float:
    # CUDA 内核精确计时
    # 使用 CUDA Event 进行 GPU 端计时，支持 CUDA Graph 捕获模式以消除 CPU 调度开销
    # Graph 模式下先捕获 N 次执行的图，然后回放测量
    # Args:
    #   f: 要计时的函数，内部执行 CUDA 内核
    #   init_stream: 是否创建新的 CUDA Stream，False 则使用当前 stream
    #   repetitions: CUDA Graph 回放的重复次数
    #   cuda_graph_repetitions: 每次 Graph 捕获包含的执行次数，设为 None 则不使用 Graph
    # Returns: 平均每次执行时间 (毫秒)
    import torch

    assert repetitions > 0

    # --- 创建 CUDA Event 用于精确计时 ---
    tic = torch.cuda.Event(enable_timing=True)
    toc = torch.cuda.Event(enable_timing=True)
    stream = torch.cuda.Stream()
    torch.cuda.synchronize()

    # --- 选择 CUDA Stream ---
    if init_stream:
        stream = torch.cuda.Stream()
    else:
        stream = torch.cuda.current_stream()

    with torch.cuda.stream(stream):
        # --- 预热执行 ---
        f()

        # --- CUDA Graph 捕获（可选） ---
        if N := cuda_graph_repetitions:
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                for _ in range(N):
                    f()
            replay = g.replay
            del g
        else:
            # 不使用 Graph：直接用原始函数
            replay = f
            N = 1

        torch.cuda.synchronize()

        # --- 正式计时：测量 repetitions 次回放的总时间 ---
        replay()
        tic.record()
        for _ in range(repetitions):
            replay()
        toc.record()
        toc.synchronize()

        # --- 计算平均执行时间 ---
        dur = tic.elapsed_time(toc)
        return dur / (N * repetitions)


def compare_memory_kernel_perf(
    *,
    baseline: Callable[[], Any],
    our_impl: Callable[[], Any],
    memory_footprint: int,  # in bytes
    description: str = " ",
    extra_kwargs: Dict[str, Any] | None = None,
    need_latency: bool = True,
) -> Tuple[float, float]:
    # 对比 baseline 和自定义实现的内存带宽性能
    # 分别测量两个实现的执行时间，计算内存带宽 (GB/s) 并输出对比日志
    # 内存带宽 = memory_footprint / (duration * 1e6)，其中 duration 单位为 ms
    # Args:
    #   baseline: 基准实现函数
    #   our_impl: 待评估的实现函数
    #   memory_footprint: 操作涉及的内存字节数
    #   description: 日志描述前缀
    #   extra_kwargs: 传递给 perf_cuda 的额外参数
    #   need_latency: 是否在日志中显示延迟 (ms)
    # Returns: (baseline_bandwidth, our_impl_bandwidth) 元组，单位 GB/s
    extra_kwargs = extra_kwargs or {}

    # --- 测量 baseline 性能 ---
    dur = perf_cuda(baseline, **extra_kwargs)
    bandwidth_0 = memory_footprint / (dur * 1e6)  # GB/s
    latency_msg = f"{dur:8.3f} ms | " if need_latency else ""
    message_0 = f"Baseline: {latency_msg}{bandwidth_0:8.3f} GB/s"

    # --- 测量自定义实现性能 ---
    dur = perf_cuda(our_impl, **extra_kwargs)
    bandwidth_1 = memory_footprint / (dur * 1e6)  # GB/s
    latency_msg = f"{dur:8.3f} ms | " if need_latency else ""
    logger.info(f"{description}{message_0} | Our Impl: {latency_msg}{bandwidth_1:8.3f} GB/s")
    return bandwidth_0, bandwidth_1
