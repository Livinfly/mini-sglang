---
name: develop-with-minisgl
description: Quick reference for developing with Mini-SGLang framework. Use when adding features, modifying components, or understanding the project structure and conventions.
---

## Project Structure

```
python/minisgl/
├── core.py          # Req, Batch, Context — central data structures
├── env.py           # Environment variables (MINISGL_* prefix)
├── utils/           # Logger, ZMQ, Registry, helpers
├── message/         # IPC message types (server ↔ tokenizer ↔ scheduler)
├── server/          # FastAPI API server (OpenAI-compatible)
├── tokenizer/       # Text ↔ token conversion
├── scheduler/       # Request scheduling, batching, KV cache management
├── engine/          # Forward engine & CUDA graph optimization
├── models/          # Llama, Qwen3 model implementations
├── layers/          # Linear, Attention, Norm, Embedding (TP-aware)
├── attention/       # FlashAttention, FlashInfer backends
├── kvcache/         # KV cache (naive, radix tree prefix sharing)
├── kernel/          # Custom CUDA kernels (TVM FFI)
├── distributed/     # Tensor parallelism communication
├── llm/             # High-level offline LLM API
└── benchmark/       # Performance tools
```

## Common Tasks

| Task | Skill |
|------|-------|
| Add new model | `/add-model` |
| Add attention backend | `/add-attention-backend` |
| Run tests/benchmarks | `/test-and-benchmark` |

## Adding a New KV Cache Strategy
1. Create `python/minisgl/kvcache/<my_manager>.py`
2. Implement `MyCacheManager(BaseCacheManager)` with `allocate()`, `free()`, etc.
3. Register with `@SUPPORTED_CACHE_MANAGER.register("mycache")` in `__init__.py`
4. Use: `python -m minisgl --cache mycache`

## Adding a CUDA Kernel
1. Write CUDA in `python/minisgl/kernel/csrc/jit/<mykernel>.cu`
2. Create Python wrapper in `python/minisgl/kernel/<mykernel>.py`
3. Use `load_jit()` for JIT compilation
4. Export in `kernel/__init__.py`

## Coding Conventions
- `from __future__ import annotations` always at top
- Type annotations required on all functions
- `init_logger(__name__)` for logging
- `assert` for internal invariants
- `ENV.VAR_NAME` for environment variables
- Prefix private methods with `_`
- `@torch.inference_mode()` for inference functions
- Use `List`, `Tuple`, `Set` from typing (not lowercase builtins)
- Line length: 100 chars (black + ruff)
- Target: Python 3.10+

## Key Dependencies
| Package | Used For |
|---------|----------|
| `torch` | Tensor ops, CUDA |
| `transformers` | Tokenizer, HF config |
| `flashinfer-python` | Attention kernels, sampling |
| `sgl-kernel` | FlashAttention v3 |
| `tvm-ffi` | CUDA kernel JIT/AOT |
| `fastapi` / `uvicorn` | API server |
| `pyzmq` / `msgpack` | IPC |
