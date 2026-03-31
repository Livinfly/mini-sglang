# `minisgl.benchmark` — Performance Benchmarking Tools

> Tools for measuring CUDA kernel performance and online inference throughput.

## Files

| File | Purpose |
|------|---------|
| `perf.py` | `perf_cuda()`, `compare_memory_kernel_perf()`: CUDA kernel timing with memory bandwidth calculation |
| `client.py` | `benchmark_one()`, `benchmark_trace()`, `process_benchmark_results()`: OpenAI-compatible online benchmarking |

## Offline Benchmarking

`perf_cuda()` measures kernel execution time using CUDA events:
```python
perf_cuda(lambda: my_kernel(args), warmup=10, repeat=100)
```

`compare_memory_kernel_perf()` compares custom kernel vs baseline, reporting bandwidth utilization.

## Online Benchmarking

`benchmark_trace()` replays request traces against a running server:
```python
from minisgl.benchmark.client import benchmark_trace
results = benchmark_trace("http://localhost:8000", trace_file="qwen_trace.jsonl")
```

## Key Dependencies

- **Depends on**: `torch`, `openai`, `pydantic`
- **Depended by**: `tests/`, `benchmark/` scripts
