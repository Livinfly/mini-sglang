---
name: test-and-benchmark
description: Run tests, benchmarks, and validation in Mini-SGLang. Use when running pytest, linting, type checking, or benchmarking the framework.
---

## Running Tests

### All / Single File / Single Function
```bash
pytest tests/                           # all tests
pytest tests/kernel/test_index.py       # single file
pytest tests/kernel/test_index.py::test_indexing  # single function
pytest -v tests/                        # verbose
pytest --no-cov tests/                  # skip coverage (faster)
```

### Standalone Execution
Tests with `@call_if_main(__name__)` can run directly:
```bash
python tests/kernel/test_index.py
```

## Lint & Type Check
```bash
ruff check --fix python/    # linter with auto-fix
black python/               # formatter
mypy python/                # type checker
pre-commit run --all-files  # all hooks
```

## Benchmarks
```bash
# Offline throughput
python benchmark/offline/bench.py

# Offline without overlap scheduling (ablation)
MINISGL_DISABLE_OVERLAP_SCHEDULING=1 python benchmark/offline/bench.py

# Online (start server first, then)
python benchmark/online/bench_simple.py
```

## Environment Variables
| Variable | Default | Purpose |
|----------|---------|---------|
| `MINISGL_DISABLE_OVERLAP_SCHEDULING` | `0` | Disable overlap scheduling |
| `LOG_LEVEL` | `INFO` | Log verbosity |
| `LOG_PID` | `0` | Show PID in logs |

## Key Reference
- `pyproject.toml` — Test/lint configuration
- `AGENTS.md` — Full build/test/style guide
