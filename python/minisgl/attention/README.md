# `minisgl.attention` — 注意力后端

> 提供可插拔的注意力后端（FlashAttention、FlashInfer），支持 CUDA 图优化。

## 文件说明

| 文件 | 用途 |
|------|------|
| `__init__.py` | 后端注册表和工厂：`create_attention_backend()`, `SUPPORTED_ATTENTION_BACKENDS` |
| `base.py` | 抽象基类：`BaseAttnBackend`, `BaseAttnMetadata`, `HybridBackend` |
| `fa.py` | FlashAttention 后端：`FlashAttentionBackend`, `FAMetadata` |
| `fi.py` | FlashInfer 后端：`FlashInferBackend`, `FIMetadata` |
| `utils.py` | CUDA 图捕获数据：`BaseCaptureData`, `make_positions()` |

## 核心抽象

- **`BaseAttnBackend`**：接口，包含 `forward()`, `prepare_metadata()`, `init_capture_graph()`, `prepare_for_capture()`, `prepare_for_replay()`
- **`BaseAttnMetadata`**：每批次的元数据（位置、序列长度、页表）
- **`HybridBackend`**：对 prefill 和 decode 使用不同后端（如 `fa,fi` = FlashAttention 做 prefill + FlashInfer 做 decode）

## 后端选择

```python
# 根据 GPU 架构自动选择
create_attention_backend("auto", config, kvcache, page_table)

# 显式选择
create_attention_backend("fi", config, kvcache, page_table)     # 仅 FlashInfer
create_attention_backend("fa,fi", config, kvcache, page_table)  # 混合：FA prefill + FI decode
```

## 关键依赖

- **依赖于**：`minisgl.core`, `minisgl.kvcache`, `minisgl.models`, `minisgl.utils`, `minisgl.distributed`, `sgl_kernel`, `flashinfer`
- **被依赖**：`engine/`, `scheduler/`, `layers/attention.py`
