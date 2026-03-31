# `minisgl.kernel` — 自定义 CUDA 内核

> 高性能自定义 CUDA 内核，用于嵌入查找、KV 缓存存储、基数比较和 NCCL 通信。

## 文件说明

| 文件 | 用途 |
|------|------|
| `__init__.py` | 重新导出所有内核函数 |
| `__main__.py` | 生成 `.clangd` 配置，供 IDE 使用 |
| `index.py` | `indexing()`：GPU 嵌入查找，支持张量并行的词表掩码 |
| `store.py` | `store_cache()`：批量 KV 缓存存储内核 |
| `radix.py` | `fast_compare_key()`：CPU 基数树节点快速比较（C++，通过 TVM FFI） |
| `tensor.py` | `test_tensor()`：张量形状/数据类型匹配验证 |
| `pynccl.py` | `init_pynccl()`, `PyNCCLCommunicator`：自定义 NCCL 通信器，支持对称内存 |
| `utils.py` | 内核加载工具：`load_aot()`, `load_jit()`, `KernelConfig` |

## CUDA 内核

| 内核 | 位置 | 说明 |
|------|------|------|
| `IndexKernel` | `csrc/jit/index.cu` | JIT 编译的嵌入查找，支持 PDL（程序化依赖启动） |
| `StoreKernel` | `csrc/jit/store.cu` | JIT 编译的批量 KV 缓存存储 |
| `NCCLWrapper` | `csrc/src/pynccl.cu` | AOT 编译的 NCCL 通信器封装 |
| `fast_compare_key` | `csrc/src/radix.cpp` | AOT 编译的基数树键比较 |

## 内核加载

内核使用 **TVM FFI** 进行 Python-CUDA 绑定：
- **JIT 内核**（`index.cu`, `store.cu`）：首次使用时编译，有缓存
- **AOT 内核**（`pynccl.cu`, `radix.cpp`）：预编译，通过 `load_aot()` 加载

## 关键依赖

- **依赖于**：`tvm_ffi`, `sgl_kernel`, `minisgl.env`, `minisgl.utils`
- **被依赖**：`kvcache/`, `layers/`, `distributed/`
