# `minisgl.utils` — 通用工具库

> 几乎所有其他模块都依赖的基础模块。

## 文件说明

| 文件 | 用途 |
|------|------|
| `__init__.py` | 重新导出所有公开符号 |
| `logger.py` | 支持 rank 感知的彩色日志（`init_logger`） |
| `mp.py` | ZMQ 消息队列（push/pull/pub/sub + 异步变体） |
| `misc.py` | 数学辅助函数（`divide_even`, `divide_up`）、`call_if_main` 装饰器、`UNSET` 哨兵值 |
| `registry.py` | 泛型 `Registry[T]`，用于可插拔后端注册 |
| `arch.py` | GPU 架构检测（`is_sm90_supported`, `is_sm100_supported`） |
| `hf.py` | HuggingFace 配置缓存（`cached_load_hf_config`） |
| `torch_utils.py` | `torch_dtype` 上下文管理器、`nvtx_annotate` 性能分析钩子 |

## 关键依赖

- **依赖于**：`zmq`, `msgpack`, `torch`（仅 `arch.py` 和 `torch_utils.py`）
- **被依赖**：所有其他模块

## 设计模式

- **注册表模式**：`Registry[T]` 被 `attention/` 和 `kvcache/` 用于注册可插拔后端（如 `@SUPPORTED_ATTENTION_BACKENDS.register("fi")`）
- **ZMQ 队列**：所有进程间通信使用 `ZmqPushQueue`/`ZmqPullQueue` 配合 msgpack 序列化
- **`call_if_main`**：测试装饰器，仅在直接执行时运行（`python test.py`），被 pytest 导入时不运行
