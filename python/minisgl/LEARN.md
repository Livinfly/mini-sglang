# Mini-SGLang Module Guide (English)

> This document explains the architecture, data flow, and inter-module dependencies of Mini-SGLang.

## System Overview

Mini-SGLang is a lightweight LLM inference framework. When a user sends a request, the data flows through these components:

```
User Request
    │
    ▼
┌──────────────┐
│ server       │  FastAPI API Server (OpenAI-compatible)
│ (api_server) │  Receives HTTP requests, manages frontend
└──────┬───────┘
       │ ZMQ (push/pull)
       ▼
┌──────────────┐
│ tokenizer    │  Tokenizer Worker Process
│ (server)     │  Converts text → token IDs and back
└──────┬───────┘
       │ ZMQ
       ▼
┌──────────────┐
│ scheduler    │  Core Scheduler (the brain)
│ (scheduler)  │  Manages request lifecycle, batching, KV cache
└──────┬───────┘
       │
       ▼
┌──────────────┐
│ engine       │  Forward Engine
│ (engine)     │  Runs model forward pass, CUDA graphs
└──────┬───────┘
       │
       ▼
┌──────────────┐
│ models       │  Model Architectures (Llama, Qwen3)
│ (models)     │  Transformer decoder layers
└──────┬───────┘
       │ uses
       ▼
┌──────────────┐
│ layers       │  Neural Network Building Blocks
│ (layers)     │  Linear, Attention, Norm, Embedding
└──────┬───────┘
       │ uses
       ▼
┌──────────────────────────────────────┐
│ attention / kvcache / kernel / distributed │
│ Low-level backends and CUDA kernels         │
└──────────────────────────────────────┘
```

## Inter-Module Dependency Map

```
server ──► scheduler ──► engine ──► models ──► layers
                │                       │         │
                ▼                       ▼         ▼
            kvcache ◄──────── attention ◄──── kernel
                │                                  │
                └──────────────────────────────────┘
                              │
                         distributed

core.py  ◄── used by almost every module (Req, Batch, Context)
env.py   ◄── used by scheduler, attention, kernel (env var config)
utils/   ◄── used by every module (logger, ZMQ, registry, helpers)
message/ ◄── used by server, tokenizer, scheduler (IPC message types)
```

## Module Quick Reference

| Module | Purpose | Key Exports |
|--------|---------|-------------|
| `core.py` | Central data structures | `Req`, `Batch`, `Context`, `SamplingParams` |
| `env.py` | Environment variable management | `ENV` singleton, `EnvInt/Bool/Float/Mem` |
| `utils/` | Shared utilities | `init_logger`, `Registry`, `ZmqPushQueue`, `call_if_main` |
| `message/` | IPC message types | `UserMsg`, `DetokenizeMsg`, `ExitMsg` |
| `server/` | FastAPI API server | `launch_server`, `ServerArgs` |
| `tokenizer/` | Tokenization workers | `tokenize_worker`, `TokenizeManager` |
| `scheduler/` | Request scheduling & batching | `Scheduler`, `SchedulerConfig` |
| `engine/` | Forward engine & CUDA graphs | `Engine`, `ForwardOutput` |
| `models/` | Model architectures | `create_model`, `load_hf_weight` |
| `layers/` | Neural network layers | `AttentionLayer`, `RMSNorm`, `Linear*` |
| `attention/` | Attention backends | `create_attention_backend`, `BaseAttnBackend` |
| `kvcache/` | KV cache management | `create_kvcache`, `BaseCacheManager` |
| `kernel/` | Custom CUDA kernels | `indexing`, `store_cache`, `fast_compare_key` |
| `distributed/` | Tensor parallelism | `DistributedCommunicator`, `set_tp_info` |
| `benchmark/` | Performance tools | `perf_cuda`, `benchmark_trace` |
| `llm/` | High-level offline LLM API | `LLM` |

## Reading Order (for newcomers)

1. **`core.py`** — Understand `Req`, `Batch`, `Context` first
2. **`env.py`** — How environment variables are managed
3. **`utils/`** — Shared helpers used everywhere
4. **`message/`** — IPC message types
5. **`layers/`** — Building blocks: Linear, Attention, Norm
6. **`models/`** — How Llama/Qwen3 are built from layers
7. **`kvcache/`** — KV cache storage and radix tree
8. **`attention/`** — FlashAttention/FlashInfer backends
9. **`kernel/`** — Custom CUDA kernels
10. **`distributed/`** — Tensor parallelism
11. **`engine/`** — Forward engine with CUDA graphs
12. **`scheduler/`** — The core scheduler
13. **`tokenizer/`** — Tokenization workers
14. **`server/`** — API server
15. **`llm/`** — High-level offline API
