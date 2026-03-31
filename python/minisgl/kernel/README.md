# `minisgl.kernel` — Custom CUDA Kernels

> Custom high-performance CUDA kernels for embedding lookup, KV cache storage, radix comparison, and NCCL communication.

## Files

| File | Purpose |
|------|---------|
| `__init__.py` | Re-exports all kernel functions |
| `__main__.py` | Generates `.clangd` config for IDE support |
| `index.py` | `indexing()`: GPU embedding lookup with optional vocab masking for tensor parallelism |
| `store.py` | `store_cache()`: Batch KV cache store kernel |
| `radix.py` | `fast_compare_key()`: CPU radix tree node comparison (C++ via TVM FFI) |
| `tensor.py` | `test_tensor()`: Tensor shape/dtype matching validation |
| `pynccl.py` | `init_pynccl()`, `PyNCCLCommunicator`: Custom NCCL communicator with symmetric memory support |
| `utils.py` | Kernel loading utilities: `load_aot()`, `load_jit()`, `KernelConfig` |

## CUDA Kernels

| Kernel | Location | Description |
|--------|----------|-------------|
| `IndexKernel` | `csrc/jit/index.cu` | JIT-compiled embedding lookup with PDL (Programmatic Dependent Launch) |
| `StoreKernel` | `csrc/jit/store.cu` | JIT-compiled batched KV cache store |
| `NCCLWrapper` | `csrc/src/pynccl.cu` | AOT-compiled NCCL communicator wrapper |
| `fast_compare_key` | `csrc/src/radix.cpp` | AOT-compiled radix tree key comparison |

## Kernel Loading

Kernels use **TVM FFI** for Python-CUDA binding:
- **JIT kernels** (`index.cu`, `store.cu`): Compiled on first use, cached
- **AOT kernels** (`pynccl.cu`, `radix.cpp`): Pre-compiled, loaded via `load_aot()`

## Key Dependencies

- **Depends on**: `tvm_ffi`, `sgl_kernel`, `minisgl.env`, `minisgl.utils`
- **Depended by**: `kvcache/`, `layers/`, `distributed/`
