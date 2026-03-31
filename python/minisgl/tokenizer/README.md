# `minisgl.tokenizer` — Tokenization & Detokenization

> Worker processes that handle text ↔ token ID conversion.

## Files

| File | Purpose |
|------|---------|
| `__init__.py` | Re-exports: `tokenize_worker` |
| `server.py` | `tokenize_worker()`: Main entry point — runs as a separate process, receives frontend messages, tokenizes, sends to scheduler |
| `tokenize.py` | `TokenizeManager`: Manages tokenization using HuggingFace tokenizer |
| `detokenize.py` | `DetokenizeManager`, `DecodeStatus`: Incremental detokenization (decodes only new tokens, not the full sequence) |

## Process Architecture

```
API Server Process ──[ZMQ]──► Tokenizer Process ──[ZMQ]──► Scheduler Process
                                                                      │
Detokenizer Process ◄──[ZMQ]─────────────────────────────────────────┘
       │
       ▼
API Server Process (streaming)
```

## Incremental Detokenization

`DecodeStatus` tracks per-request state for efficient streaming:
- Maintains a buffer of generated token IDs
- On each new token, decodes only the delta (not the full sequence)
- Handles special tokens and whitespace correctly

## Key Dependencies

- **Depends on**: `transformers` (for `AutoTokenizer`), `minisgl.message`, `minisgl.utils`
- **Depended by**: `server/`, `llm/`
