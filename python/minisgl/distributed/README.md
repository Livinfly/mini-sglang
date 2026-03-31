# `minisgl.distributed` — Tensor Parallelism Communication

> Provides the communication layer for tensor parallelism across multiple GPUs.

## Files

| File | Purpose |
|------|---------|
| `__init__.py` | Re-exports public API |
| `info.py` | `DistributedInfo` (rank, size), global TP info management: `set_tp_info()`, `get_tp_info()` |
| `impl.py` | Communication implementations: `TorchDistributedImpl`, `PyNCCLDistributedImpl`, `DistributedCommunicator` |

## Communication Backends

| Backend | Class | Description |
|---------|-------|-------------|
| PyTorch | `TorchDistributedImpl` | Default, uses `torch.distributed` |
| PyNCCL | `PyNCCLDistributedImpl` | Custom NCCL wrapper with symmetric memory, lower overhead |

The `DistributedCommunicator` uses a **plugin stack**: operations go to the last registered plugin. `enable_pynccl_distributed()` pushes the PyNCCL plugin on top.

## Operations

| Operation | Used By | Description |
|-----------|---------|-------------|
| `all_reduce` | `LinearOProj`, `LinearRowParallel` | Sum partial results across TP ranks |
| `all_gather` | `ParallelLMHead` | Gather logits from all TP ranks |

## Key Dependencies

- **Depends on**: `torch.distributed`, `minisgl.kernel` (for `PyNCCLCommunicator`)
- **Depended by**: `layers/`, `attention/`, `engine/`, `scheduler/`
