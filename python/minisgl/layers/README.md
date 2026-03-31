# `minisgl.layers` — 神经网络构建模块

> 支持张量并行的神经网络层，用于构建 Transformer 模型。

## 文件说明

| 文件 | 用途 |
|------|------|
| `__init__.py` | 重新导出所有层类 |
| `base.py` | 基类：`BaseOP`, `StateLessOP`, `OPList` — 所有层的通用接口 |
| `linear.py` | 并行线性层：`LinearQKVMerged`, `LinearColParallelMerged`, `LinearOProj`, `LinearRowParallel` |
| `attention.py` | `AttentionLayer`：完整的多头注意力，支持张量并行 |
| `norm.py` | `RMSNorm`, `RMSNormFused`：均方根归一化（通过 flashinfer 融合） |
| `rotary.py` | `RotaryEmbedding`, `get_rope()`：旋转位置编码（RoPE） |
| `activation.py` | `silu_and_mul()`：SiLU 激活 + 门控（通过 flashinfer 融合） |
| `embedding.py` | `VocabParallelEmbedding`, `ParallelLMHead`：词表分片嵌入和 LM 头 |

## 张量并行策略

每层都知道如何在 GPU 间分片：

| 层 | TP 策略 | 通信操作 |
|----|---------|----------|
| `LinearQKVMerged` | 列并行（Q,K,V 头分片） | 无（本地） |
| `LinearColParallelMerged` | 列并行 | 无（本地） |
| `LinearRowParallel` | 行并行 | 矩阵乘后 `all_reduce` |
| `LinearOProj` | 行并行（输入分片） | 矩阵乘后 `all_reduce` |
| `VocabParallelEmbedding` | 词表分片 | 无（本地） |
| `ParallelLMHead` | 词表分片 | logits `all_gather` |

## 关键依赖

- **依赖于**：`minisgl.distributed`, `minisgl.kernel`, `flashinfer`
- **被依赖**：`models/`
