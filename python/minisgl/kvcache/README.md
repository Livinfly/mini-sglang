# `minisgl.kvcache` — KV Cache Management

> Manages Key-Value cache storage with two strategies: naive (simple allocation) and radix tree (prefix sharing).

## Files

| File | Purpose |
|------|---------|
| `__init__.py` | Cache manager registry and factory: `create_kvcache()`, `create_cache_manager()` |
| `base.py` | Abstract base classes: `BaseKVCache`, `BaseCacheManager`, `BaseCacheHandle`, `SizeInfo` |
| `mha_pool.py` | `MHAKVCache`: Multi-head attention KV cache pool, stores K/V tensors per layer |
| `naive_manager.py` | `NaiveCacheManager`: Simple page-based allocation without prefix sharing |
| `radix_manager.py` | `RadixCacheManager`: Radix tree for prefix sharing (the key optimization in SGLang) |

## Key Abstractions

- **`BaseKVCache`**: Interface for storing/retrieving K and V tensors per layer. Key methods: `store_kv()`, `k_cache()`, `v_cache()`
- **`BaseCacheManager`**: Interface for allocating/freeing cache pages. Key methods: `allocate()`, `free()`, `free_and_cache_finished_req()`
- **`BaseCacheHandle`**: Opaque handle returned by cache managers, tracks allocated pages for a request

## Radix Tree (Core Innovation)

The radix tree (`RadixCacheManager`) enables **prefix sharing**: if multiple requests share a common prompt prefix, their KV cache is stored once and reused. This is the key optimization that makes SGLang efficient for multi-turn conversations and few-shot prompts.

```
Root
├── "Hello, " ──► [cached pages for "Hello, "]
│   ├── "how are you?" ──► Request A
│   └── "what's up?"   ──► Request B (reuses "Hello, " cache)
└── "Goodbye, " ──► [cached pages for "Goodbye, "]
```

## Key Dependencies

- **Depends on**: `minisgl.kernel` (for `store_cache`, `fast_compare_key`)
- **Depended by**: `attention/`, `scheduler/`, `engine/`
