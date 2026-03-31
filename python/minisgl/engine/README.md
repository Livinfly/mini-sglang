# `minisgl.engine` — Forward Engine & CUDA Graphs

> Executes the model forward pass with CUDA graph optimization for decode batches.

## Files

| File | Purpose |
|------|---------|
| `__init__.py` | Re-exports: `Engine`, `EngineConfig`, `ForwardOutput`, `BatchSamplingArgs` |
| `config.py` | `EngineConfig`: Engine-level configuration (model, dtype, CUDA graph batch sizes) |
| `engine.py` | `Engine`: Main forward engine. Loads model, manages CUDA graphs, runs `forward_batch()` |
| `graph.py` | `GraphRunner`: Captures and replays CUDA graphs for decode batches |
| `sample.py` | `Sampler`, `BatchSamplingArgs`: Token sampling using flashinfer |

## Forward Pass Flow

```
Scheduler calls engine.forward_batch(batch, sample_args)
    │
    ├──► if batch.is_prefill:
    │        run normal forward (no CUDA graph)
    │
    ├──► if batch.is_decode and bs in graph_sizes:
    │        replay CUDA graph (fast path)
    │
    ├──► if batch.is_decode and bs not in graph_sizes:
    │        pad batch to nearest graph size, replay graph
    │
    ▼
engine.forward() → model(batch) → logits → sampler → next_tokens
    │
    ▼
ForwardOutput(next_tokens_gpu, next_tokens_cpu, copy_done_event)
```

## CUDA Graph Optimization

CUDA graphs capture the entire decode forward pass into a single graph. On replay, the GPU executes the graph with minimal CPU overhead — critical for low-latency inference.

- **Capture**: During startup, graphs are captured for each configured batch size (`cuda_graph_bs`)
- **Replay**: During inference, the appropriate graph is replayed with updated input/output buffers
- **Padding**: If actual batch size doesn't match a captured size, the batch is padded with dummy requests

## Key Dependencies

- **Depends on**: `minisgl.models`, `minisgl.layers`, `minisgl.attention`, `minisgl.kvcache`, `minisgl.distributed`, `minisgl.core`
- **Depended by**: `scheduler/`, `llm/`
