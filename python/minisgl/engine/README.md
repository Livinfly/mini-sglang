# `minisgl.engine` — 前向引擎与 CUDA 图

> 执行模型前向传播，对 decode 批次使用 CUDA 图优化。

## 文件说明

| 文件 | 用途 |
|------|------|
| `__init__.py` | 重新导出：`Engine`, `EngineConfig`, `ForwardOutput`, `BatchSamplingArgs` |
| `config.py` | `EngineConfig`：引擎级配置（模型、数据类型、CUDA 图批次大小） |
| `engine.py` | `Engine`：主前向引擎。加载模型，管理 CUDA 图，运行 `forward_batch()` |
| `graph.py` | `GraphRunner`：捕获和重放 decode 批次的 CUDA 图 |
| `sample.py` | `Sampler`, `BatchSamplingArgs`：使用 flashinfer 进行 token 采样 |

## 前向传播流程

```
调度器调用 engine.forward_batch(batch, sample_args)
    │
    ├──► 如果 batch.is_prefill：
    │        运行普通前向传播（无 CUDA 图）
    │
    ├──► 如果 batch.is_decode 且 bs 在 graph_sizes 中：
    │        重放 CUDA 图（快速路径）
    │
    ├──► 如果 batch.is_decode 且 bs 不在 graph_sizes 中：
    │        将批次填充到最近的图大小，重放图
    │
    ▼
engine.forward() → model(batch) → logits → sampler → next_tokens
    │
    ▼
ForwardOutput(next_tokens_gpu, next_tokens_cpu, copy_done_event)
```

## CUDA 图优化

CUDA 图将整个 decode 前向传播捕获为单个图。重放时，GPU 以最小 CPU 开销执行图——这对低延迟推理至关重要。

- **捕获**：启动期间，为每个配置的批次大小（`cuda_graph_bs`）捕获图
- **重放**：推理期间，用更新的输入/输出缓冲区重放适当的图
- **填充**：如果实际批次大小与捕获大小不匹配，用虚拟请求填充批次

## 关键依赖

- **依赖于**：`minisgl.models`, `minisgl.layers`, `minisgl.attention`, `minisgl.kvcache`, `minisgl.distributed`, `minisgl.core`
- **被依赖**：`scheduler/`, `llm/`
