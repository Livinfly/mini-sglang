# `minisgl.message` — Inter-Process Message Types

> Defines all message types exchanged between server, tokenizer, scheduler, and detokenizer processes.

## Files

| File | Purpose |
|------|---------|
| `__init__.py` | Re-exports all message classes |
| `utils.py` | Serialization helpers: `serialize_type`/`deserialize_type` for torch tensors and numpy arrays |
| `frontend.py` | Messages from API server → tokenizer: `BaseFrontendMsg`, `UserReply`, `BatchFrontendMsg` |
| `backend.py` | Messages from tokenizer → scheduler: `BaseBackendMsg`, `UserMsg`, `ExitMsg`, `BatchBackendMsg` |
| `tokenizer.py` | Messages from scheduler → detokenizer: `BaseTokenizerMsg`, `DetokenizeMsg`, `TokenizeMsg`, `BatchTokenizerMsg` |

## Message Flow

```
API Server ──[frontend msg]──► Tokenizer ──[backend msg]──► Scheduler
                                                              │
                                                              ▼
Detokenizer ◄──[tokenizer msg]──────────────────────────────┘
      │
      ▼
API Server (streaming response)
```

## Key Dependencies

- **Depends on**: `minisgl.core` (for `SamplingParams`, `Req`)
- **Depended by**: `server/`, `tokenizer/`, `scheduler/`, `llm/`

## Serialization

All messages implement `encoder()`/`decoder()` classmethods for msgpack serialization. Torch tensors and numpy arrays are handled specially via `serialize_type`/`deserialize_type` in `utils.py`.
