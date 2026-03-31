# `minisgl.server` — FastAPI API Server

> OpenAI-compatible HTTP API server for LLM inference.

## Files

| File | Purpose |
|------|---------|
| `__init__.py` | Re-exports: `launch_server` |
| `args.py` | `ServerArgs`, `parse_args()`: Command-line argument parsing |
| `launch.py` | `launch_server()`: Spawns all worker processes (tokenizer, scheduler, detokenizer) |
| `api_server.py` | `FrontendManager`, FastAPI `app`: HTTP endpoints (`/v1/chat/completions`, `/generate`) |

## Process Startup

`launch_server()` spawns these processes:
1. **Tokenizer process**: Receives HTTP requests, tokenizes text
2. **Scheduler process**: Core inference loop (one per TP rank)
3. **Detokenizer process**: Converts token IDs back to text for streaming
4. **API server process**: FastAPI server (main process)

All processes communicate via ZMQ push/pull queues.

## API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/v1/chat/completions` | POST | OpenAI-compatible chat completion |
| `/generate` | POST | Simple text generation |
| `/v1/models` | GET | List available models |

## Key Dependencies

- **Depends on**: `fastapi`, `uvicorn`, `minisgl.scheduler`, `minisgl.tokenizer`, `minisgl.message`
- **Depended by**: `__main__.py`, `shell.py`
