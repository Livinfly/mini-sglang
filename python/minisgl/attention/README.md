# `minisgl.attention` — Attention Backends

> Provides pluggable attention backends (FlashAttention, FlashInfer) with CUDA graph support.

## Files

| File | Purpose |
|------|---------|
| `__init__.py` | Backend registry and factory: `create_attention_backend()`, `SUPPORTED_ATTENTION_BACKENDS` |
| `base.py` | Abstract base classes: `BaseAttnBackend`, `BaseAttnMetadata`, `HybridBackend` |
| `fa.py` | FlashAttention backend: `FlashAttentionBackend`, `FAMetadata` |
| `fi.py` | FlashInfer backend: `FlashInferBackend`, `FIMetadata` |
| `utils.py` | CUDA graph capture data: `BaseCaptureData`, `make_positions()` |

## Key Abstractions

- **`BaseAttnBackend`**: Interface with `forward()`, `prepare_metadata()`, `init_capture_graph()`, `prepare_for_capture()`, `prepare_for_replay()`
- **`BaseAttnMetadata`**: Per-batch metadata (positions, sequence lengths, page tables)
- **`HybridBackend`**: Uses different backends for prefill vs decode (e.g., `fa,fi` = FlashAttention for prefill, FlashInfer for decode)

## Backend Selection

```python
# Auto-select based on GPU architecture
create_attention_backend("auto", config, kvcache, page_table)

# Explicit selection
create_attention_backend("fi", config, kvcache, page_table)     # FlashInfer only
create_attention_backend("fa,fi", config, kvcache, page_table)  # Hybrid: FA prefill + FI decode
```

## Key Dependencies

- **Depends on**: `minisgl.core`, `minisgl.kvcache`, `minisgl.models`, `minisgl.utils`, `minisgl.distributed`, `sgl_kernel`, `flashinfer`
- **Depended by**: `engine/`, `scheduler/`, `layers/attention.py`
