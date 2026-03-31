# `minisgl.layers` — Neural Network Building Blocks

> Tensor-parallel-aware neural network layers used to build transformer models.

## Files

| File | Purpose |
|------|---------|
| `__init__.py` | Re-exports all layer classes |
| `base.py` | Base classes: `BaseOP`, `StateLessOP`, `OPList` — common interface for all layers |
| `linear.py` | Parallel linear layers: `LinearQKVMerged`, `LinearColParallelMerged`, `LinearOProj`, `LinearRowParallel` |
| `attention.py` | `AttentionLayer`: Full multi-head attention with tensor parallelism |
| `norm.py` | `RMSNorm`, `RMSNormFused`: Root Mean Square normalization (fused via flashinfer) |
| `rotary.py` | `RotaryEmbedding`, `get_rope()`: Rotary Position Embedding (RoPE) |
| `activation.py` | `silu_and_mul()`: SiLU activation with gating (fused via flashinfer) |
| `embedding.py` | `VocabParallelEmbedding`, `ParallelLMHead`: Vocabulary-sharded embedding and LM head |

## Tensor Parallelism Strategy

Each layer knows how to shard itself across GPUs:

| Layer | TP Strategy | Communication |
|-------|-------------|---------------|
| `LinearQKVMerged` | Column-parallel (Q,K,V heads split) | None (local) |
| `LinearColParallelMerged` | Column-parallel | None (local) |
| `LinearRowParallel` | Row-parallel | `all_reduce` after matmul |
| `LinearOProj` | Row-parallel (input split) | `all_reduce` after matmul |
| `VocabParallelEmbedding` | Vocabulary split | None (local) |
| `ParallelLMHead` | Vocabulary split | `all_gather` for logits |

## Key Dependencies

- **Depends on**: `minisgl.distributed`, `minisgl.kernel`, `flashinfer`
- **Depended by**: `models/`
