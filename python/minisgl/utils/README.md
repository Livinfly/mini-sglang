# `minisgl.utils` — Shared Utilities

> Foundation module used by virtually every other module.

## Files

| File | Purpose |
|------|---------|
| `__init__.py` | Re-exports all public symbols |
| `logger.py` | Rank-aware colored logger (`init_logger`) |
| `mp.py` | ZMQ message queues (push/pull/pub/sub + async variants) |
| `misc.py` | Math helpers (`divide_even`, `divide_up`), `call_if_main` decorator, `UNSET` sentinel |
| `registry.py` | Generic `Registry[T]` for pluggable backends |
| `arch.py` | GPU architecture detection (`is_sm90_supported`, `is_sm100_supported`) |
| `hf.py` | HuggingFace config caching (`cached_load_hf_config`) |
| `torch_utils.py` | `torch_dtype` context manager, `nvtx_annotate` profiler hook |

## Key Dependencies

- **Depends on**: `zmq`, `msgpack`, `torch` (only `arch.py` and `torch_utils.py`)
- **Depended by**: Every other module

## Design Patterns

- **Registry Pattern**: `Registry[T]` is used by `attention/` and `kvcache/` to register pluggable backends (e.g., `@SUPPORTED_ATTENTION_BACKENDS.register("fi")`)
- **ZMQ Queues**: All inter-process communication uses `ZmqPushQueue`/`ZmqPullQueue` with msgpack serialization
- **`call_if_main`**: Test decorator that only runs the function when executed directly (`python test.py`), not when imported by pytest
