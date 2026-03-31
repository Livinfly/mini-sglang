# `minisgl.kvcache` — KV 缓存管理

> 管理 Key-Value 缓存存储，支持两种策略：朴素（简单分配）和基数树（前缀共享）。

## 文件说明

| 文件 | 用途 |
|------|------|
| `__init__.py` | 缓存管理器注册表和工厂：`create_kvcache()`, `create_cache_manager()` |
| `base.py` | 抽象基类：`BaseKVCache`, `BaseCacheManager`, `BaseCacheHandle`, `SizeInfo` |
| `mha_pool.py` | `MHAKVCache`：多头注意力 KV 缓存池，按层存储 K/V 张量 |
| `naive_manager.py` | `NaiveCacheManager`：简单页分配，无前缀共享 |
| `radix_manager.py` | `RadixCacheManager`：基数树前缀共享（SGLang 的核心优化） |

## 核心抽象

- **`BaseKVCache`**：存储/检索每层 K 和 V 张量的接口。关键方法：`store_kv()`, `k_cache()`, `v_cache()`
- **`BaseCacheManager`**：分配/释放缓存页的接口。关键方法：`allocate()`, `free()`, `free_and_cache_finished_req()`
- **`BaseCacheHandle`**：缓存管理器返回的不透明句柄，跟踪请求分配的页

## 基数树（核心创新）

基数树（`RadixCacheManager`）实现**前缀共享**：如果多个请求共享公共提示前缀，它们的 KV 缓存只存储一次并复用。这是 SGLang 在多轮对话和 few-shot 提示场景下高效的关键优化。

```
根节点
├── "Hello, " ──► [缓存的 "Hello, " 页面]
│   ├── "how are you?" ──► 请求 A
│   └── "what's up?"   ──► 请求 B（复用 "Hello, " 缓存）
└── "Goodbye, " ──► [缓存的 "Goodbye, " 页面]
```

## 关键依赖

- **依赖于**：`minisgl.kernel`（`store_cache`, `fast_compare_key`）
- **被依赖**：`attention/`, `scheduler/`, `engine/`
