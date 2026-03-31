# AGENTS.md - Mini-SGLang Development Guide

## Build & Installation

```bash
# Install in development mode
uv pip install -e .

# Install with dev dependencies
uv pip install -e ".[dev]"
```

## Lint & Type Check

```bash
# Run ruff linter (auto-fix)
ruff check --fix python/

# Run black formatter
black python/

# Run mypy type checker
mypy python/

# Run pre-commit hooks
pre-commit run --all-files
```

## Testing

```bash
# Run all tests
pytest tests/

# Run a single test file
pytest tests/kernel/test_index.py

# Run a specific test function
pytest tests/kernel/test_index.py::test_indexing

# Run tests with verbose output
pytest -v tests/

# Run tests without coverage (faster)
pytest --no-cov tests/
```

Tests use `@call_if_main(__name__)` decorator for standalone execution:
```bash
python tests/kernel/test_index.py
```

## Code Style Guidelines

### Imports
- Always use `from __future__ import annotations` at the top
- Standard library imports first, then third-party, then local
- Use `TYPE_CHECKING` block for type-only imports to avoid circular dependencies
- Example:
```python
from __future__ import annotations
from typing import TYPE_CHECKING, List, Literal
import torch
from minisgl.utils import init_logger

if TYPE_CHECKING:
    from minisgl.engine import ForwardOutput
```

### Type Annotations
- All functions must have type annotations (enforced by mypy `disallow_untyped_defs`)
- Use `| None` instead of `Optional[X]` (Python 3.10+ style)
- Use `List`, `Tuple`, `Set` from typing (not lowercase builtins)
- Use `TypeAlias` for complex type definitions
- Use `Generic[T]` with `TypeVar` for generic classes

### Naming Conventions
- Classes: PascalCase (`SchedulerConfig`, `BaseAttnBackend`)
- Functions/methods: snake_case (`run_forever`, `get_global_ctx`)
- Constants: UPPER_SNAKE_CASE (`MINISGL_ENV_PREFIX`)
- Private: prefix with `_` (`_process_one_msg`, `_GLOBAL_CTX`)
- Test functions: `test_*` prefix

### Dataclasses
- Use `@dataclass` for data containers
- Use `field(init=False)` for fields set after initialization
- Use `@property` for computed attributes

### Error Handling
- Use `assert` for internal invariants and preconditions
- Use `raise NotImplementedError` for unsupported operations
- Use logger for warnings: `logger.warning_rank0()`, `logger.error()`

### Logging
- Use `init_logger(__name__)` to create module loggers
- Use rank-aware methods: `logger.info_rank0()`, `logger.debug_rank0()`
- Only rank 0 logs to avoid duplication in multi-GPU setups

### CUDA/PyTorch Patterns
- Use `@torch.inference_mode()` for inference-only functions
- Use `torch.cuda.Stream` for async operations
- Use `torch.cuda.synchronize()` when needed
- Check tensor properties: `tensor.is_cpu`, `tensor.is_contiguous()`

### Environment Variables
- Prefix all env vars with `MINISGL_`
- Use `EnvInt`, `EnvBool`, `EnvFloat`, `EnvMem` helpers from `minisgl.env`
- Access via `ENV.VAR_NAME` singleton

### Module Structure
- Each subpackage has `__init__.py` with explicit `__all__`
- Use relative imports within subpackages (`from .base import BaseOP`)
- Keep files focused: one logical component per file

### Formatting
- Line length: 100 characters (black + ruff)
- Target Python version: 3.10
- Use black for formatting, ruff for linting
- C++/CUDA files: clang-format with project `.clang-format`

## Project Structure

```
python/minisgl/
├── attention/     # Attention backends (FlashAttention, FlashInfer)
├── benchmark/     # Performance benchmarking utilities
├── distributed/   # Tensor parallelism and communication
├── engine/        # Forward engine and CUDA graphs
├── kernel/        # Custom CUDA kernels
├── kvcache/       # KV cache management (radix, naive)
├── layers/        # Neural network layers (linear, norm, attention)
├── llm/           # High-level LLM interface
├── message/       # Inter-process message types
├── models/        # Model implementations (llama, qwen3)
├── scheduler/     # Request scheduling and batching
├── server/        # API server (FastAPI)
├── tokenizer/     # Tokenization and detokenization
├── utils/         # Shared utilities
├── core.py        # Core data structures (Req, Batch, Context)
├── env.py         # Environment variable management
└── shell.py       # Interactive chat shell
```

## Key Patterns

### Context Management
```python
# Global context pattern
set_global_ctx(ctx)
ctx = get_global_ctx()

# Batch context manager
with ctx.forward_batch(batch):
    # forward pass
```

### ZMQ Communication
```python
# Push/Pull queues for inter-process communication
queue = ZmqPushQueue(addr, encoder=MsgClass.encoder)
queue = ZmqPullQueue(addr, decoder=MsgClass.decoder)
```

### Test Pattern
```python
@torch.inference_mode()
@call_if_main(__name__)
def test_something():
    # test code
    assert condition, f"Error message: {detail}"
```
