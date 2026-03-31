# `minisgl.distributed` — 张量并行通信

> 提供多 GPU 张量并行的通信层。

## 文件说明

| 文件 | 用途 |
|------|------|
| `__init__.py` | 重新导出公开 API |
| `info.py` | `DistributedInfo`（rank, size），全局 TP 信息管理：`set_tp_info()`, `get_tp_info()` |
| `impl.py` | 通信实现：`TorchDistributedImpl`, `PyNCCLDistributedImpl`, `DistributedCommunicator` |

## 通信后端

| 后端 | 类 | 说明 |
|------|------|------|
| PyTorch | `TorchDistributedImpl` | 默认，使用 `torch.distributed` |
| PyNCCL | `PyNCCLDistributedImpl` | 自定义 NCCL 封装，支持对称内存，开销更低 |

`DistributedCommunicator` 使用**插件栈**：操作发送到最后注册的插件。`enable_pynccl_distributed()` 将 PyNCCL 插件压入栈顶。

## 通信操作

| 操作 | 使用者 | 说明 |
|------|--------|------|
| `all_reduce` | `LinearOProj`, `LinearRowParallel` | 跨 TP rank 求和部分结果 |
| `all_gather` | `ParallelLMHead` | 收集所有 TP rank 的 logits |

## 关键依赖

- **依赖于**：`torch.distributed`, `minisgl.kernel`（`PyNCCLCommunicator`）
- **被依赖**：`layers/`, `attention/`, `engine/`, `scheduler/`
