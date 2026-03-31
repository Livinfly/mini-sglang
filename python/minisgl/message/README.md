# `minisgl.message` — 进程间消息类型

> 定义 server、tokenizer、scheduler、detokenizer 进程之间交换的所有消息类型。

## 文件说明

| 文件 | 用途 |
|------|------|
| `__init__.py` | 重新导出所有消息类 |
| `utils.py` | 序列化辅助：`serialize_type`/`deserialize_type`，处理 torch 张量和 numpy 数组 |
| `frontend.py` | API 服务器 → 分词器的消息：`BaseFrontendMsg`, `UserReply`, `BatchFrontendMsg` |
| `backend.py` | 分词器 → 调度器的消息：`BaseBackendMsg`, `UserMsg`, `ExitMsg`, `BatchBackendMsg` |
| `tokenizer.py` | 调度器 → 反分词器的消息：`BaseTokenizerMsg`, `DetokenizeMsg`, `TokenizeMsg`, `BatchTokenizerMsg` |

## 消息流

```
API 服务器 ──[前端消息]──► 分词器 ──[后端消息]──► 调度器
                                                     │
                                                     ▼
反分词器 ◄─[分词器消息]─────────────────────────────┘
    │
    ▼
API 服务器（流式响应）
```

## 关键依赖

- **依赖于**：`minisgl.core`（`SamplingParams`, `Req`）
- **被依赖**：`server/`, `tokenizer/`, `scheduler/`, `llm/`

## 序列化

所有消息实现 `encoder()`/`decoder` 类方法用于 msgpack 序列化。Torch 张量和 numpy 数组通过 `utils.py` 中的 `serialize_type`/`deserialize_type` 特殊处理。
