# `minisgl.server` — FastAPI API 服务器

> 兼容 OpenAI 协议的 LLM 推理 HTTP API 服务器。

## 文件说明

| 文件 | 用途 |
|------|------|
| `__init__.py` | 重新导出：`launch_server` |
| `args.py` | `ServerArgs`, `parse_args()`：命令行参数解析 |
| `launch.py` | `launch_server()`：启动所有工作进程（分词器、调度器、反分词器） |
| `api_server.py` | `FrontendManager`, FastAPI `app`：HTTP 端点（`/v1/chat/completions`, `/generate`） |

## 进程启动

`launch_server()` 启动以下进程：
1. **分词器进程**：接收 HTTP 请求，分词文本
2. **调度器进程**：核心推理循环（每个 TP rank 一个）
3. **反分词器进程**：将 token ID 转回文本，支持流式传输
4. **API 服务器进程**：FastAPI 服务器（主进程）

所有进程通过 ZMQ push/pull 队列通信。

## API 端点

| 端点 | 方法 | 说明 |
|------|------|------|
| `/v1/chat/completions` | POST | 兼容 OpenAI 的聊天补全 |
| `/generate` | POST | 简单文本生成 |
| `/v1/models` | GET | 列出可用模型 |

## 关键依赖

- **依赖于**：`fastapi`, `uvicorn`, `minisgl.scheduler`, `minisgl.tokenizer`, `minisgl.message`
- **被依赖**：`__main__.py`, `shell.py`
