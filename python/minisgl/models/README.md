# `minisgl.models` — 模型架构

> Transformer 模型实现（Llama、Qwen3），由 `minisgl.layers` 构建而成。

## 文件说明

| 文件 | 用途 |
|------|------|
| `__init__.py` | 模型工厂：`create_model(model_config)` |
| `base.py` | `BaseLLMModel`：抽象基类，定义 `forward()` 和 `load_weights()` 接口 |
| `config.py` | `ModelConfig`, `RotaryConfig`：从 HuggingFace 配置解析的模型超参数 |
| `llama.py` | `LlamaForCausalLM`, `LlamaModel`, `LlamaDecoderLayer` |
| `qwen3.py` | `Qwen3ForCausalLM`, `Qwen3Model`, `Qwen3DecoderLayer` |
| `utils.py` | 共享组件：`GatedMLP`（SwiGLU）, `RopeAttn`（带 RoPE 的注意力） |
| `weight.py` | `load_hf_weight()`：从 HuggingFace safetensors 格式加载权重 |

## 模型架构

Llama 和 Qwen3 遵循相同的模式：

```
VocabParallelEmbedding
    │
    ▼
┌─────────────────────────────────┐
│  LlamaDecoderLayer × N          │
│  ┌───────────────────────────┐  │
│  │ RMSNorm                   │  │
│  │ RopeAttn (QKVMerged + O)  │  │
│  │ RMSNorm                   │  │
│  │ GatedMLP (gate + up + down)│ │
│  └───────────────────────────┘  │
└─────────────────────────────────┘
    │
    ▼
RMSNorm
    │
    ▼
ParallelLMHead（logits）
```

## 添加新模型

1. 创建 `mymodel.py`，实现 `MyModelForCausalLM(BaseLLMModel)`
2. 使用 `minisgl.layers` 中的层实现 `__init__()`
3. 在 `__init__.py` 中用 `@BaseLLMModel.register("mymodel")` 注册
4. 权重加载通过 `load_hf_weight()` + 名称映射自动完成

## 关键依赖

- **依赖于**：`minisgl.layers`, `minisgl.core`, `transformers`
- **被依赖**：`engine/`, `scheduler/`
