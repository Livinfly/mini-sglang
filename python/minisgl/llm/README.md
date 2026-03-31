# `minisgl.llm` — 高级离线 LLM API

> 提供简单的 `LLM` 类，用于无需运行服务器的离线批量推理。

## 文件说明

| 文件 | 用途 |
|------|------|
| `__init__.py` | 重新导出：`LLM` |
| `llm.py` | `LLM`：高级 API，封装 `Scheduler` 用于编程调用 |

## 使用方式

```python
from minisgl.llm import LLM

llm = LLM(model_path="meta-llama/Llama-3.1-8B-Instruct", tp_size=1)
outputs = llm.generate(["Hello, world!", "What is AI?"], max_tokens=100)
```

## 设计

`LLM` 继承自 `Scheduler`，并添加：
- `generate()`：同步批量生成
- `RequestStatus` / `RequestAllFinished`：请求跟踪，用于检测完成状态

它在进程内运行调度器（而非独立进程），适用于 notebook 和批处理脚本。

## 关键依赖

- **依赖于**：`minisgl.scheduler`, `minisgl.message`, `minisgl.core`
- **被依赖**：用户脚本, `benchmark/offline/bench.py`
