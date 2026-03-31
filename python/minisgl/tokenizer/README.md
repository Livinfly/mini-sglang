# `minisgl.tokenizer` — 分词与反分词

> 处理文本 ↔ token ID 转换的工作进程。

## 文件说明

| 文件 | 用途 |
|------|------|
| `__init__.py` | 重新导出：`tokenize_worker` |
| `server.py` | `tokenize_worker()`：主入口点——作为独立进程运行，接收前端消息，分词后发送给调度器 |
| `tokenize.py` | `TokenizeManager`：使用 HuggingFace 分词器管理分词 |
| `detokenize.py` | `DetokenizeManager`, `DecodeStatus`：增量反分词（仅解码新 token，而非整个序列） |

## 进程架构

```
API 服务器进程 ──[ZMQ]──► 分词器进程 ──[ZMQ]──► 调度器进程
                                                          │
反分词器进程 ◄──[ZMQ]────────────────────────────────────┘
    │
    ▼
API 服务器进程（流式）
```

## 增量反分词

`DecodeStatus` 跟踪每个请求的状态，实现高效流式传输：
- 维护已生成 token ID 的缓冲区
- 每个新 token 时，仅解码增量（而非完整序列）
- 正确处理特殊 token 和空格

## 关键依赖

- **依赖于**：`transformers`（`AutoTokenizer`）, `minisgl.message`, `minisgl.utils`
- **被依赖**：`server/`, `llm/`
