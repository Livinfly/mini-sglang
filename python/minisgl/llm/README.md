# `minisgl.llm` — High-Level Offline LLM API

> Provides a simple `LLM` class for offline batch inference without running a server.

## Files

| File | Purpose |
|------|---------|
| `__init__.py` | Re-exports: `LLM` |
| `llm.py` | `LLM`: High-level API that wraps `Scheduler` for programmatic use |

## Usage

```python
from minisgl.llm import LLM

llm = LLM(model_path="meta-llama/Llama-3.1-8B-Instruct", tp_size=1)
outputs = llm.generate(["Hello, world!", "What is AI?"], max_tokens=100)
```

## Design

`LLM` inherits from `Scheduler` and adds:
- `generate()`: Synchronous batch generation
- `RequestStatus` / `RequestAllFinished`: Request tracking for completion detection

It runs the scheduler in-process (not as a separate process), making it suitable for notebooks and batch scripts.

## Key Dependencies

- **Depends on**: `minisgl.scheduler`, `minisgl.message`, `minisgl.core`
- **Depended by**: User scripts, `benchmark/offline/bench.py`
