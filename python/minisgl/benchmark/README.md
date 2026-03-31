# `minisgl.benchmark` — 性能基准测试工具

> 用于测量 CUDA 内核性能和在线推理吞吐量的工具。

## 文件说明

| 文件 | 用途 |
|------|------|
| `perf.py` | `perf_cuda()`, `compare_memory_kernel_perf()`：CUDA 内核计时，含内存带宽计算 |
| `client.py` | `benchmark_one()`, `benchmark_trace()`, `process_benchmark_results()`：兼容 OpenAI 的在线基准测试 |

## 离线基准测试

`perf_cuda()` 使用 CUDA 事件测量内核执行时间：
```python
perf_cuda(lambda: my_kernel(args), warmup=10, repeat=100)
```

`compare_memory_kernel_perf()` 比较自定义内核与基线，报告带宽利用率。

## 在线基准测试

`benchmark_trace()` 对运行中的服务器重放请求跟踪：
```python
from minisgl.benchmark.client import benchmark_trace
results = benchmark_trace("http://localhost:8000", trace_file="qwen_trace.jsonl")
```

## 关键依赖

- **依赖于**：`torch`, `openai`, `pydantic`
- **被依赖**：`tests/`, `benchmark/` 脚本
