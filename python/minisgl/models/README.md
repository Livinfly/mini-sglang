# `minisgl.models` — Model Architectures

> Transformer model implementations (Llama, Qwen3) built from `minisgl.layers`.

## Files

| File | Purpose |
|------|---------|
| `__init__.py` | Model factory: `create_model(model_config)` |
| `base.py` | `BaseLLMModel`: Abstract base with `forward()` and `load_weights()` interface |
| `config.py` | `ModelConfig`, `RotaryConfig`: Model hyperparameters parsed from HuggingFace config |
| `llama.py` | `LlamaForCausalLM`, `LlamaModel`, `LlamaDecoderLayer` |
| `qwen3.py` | `Qwen3ForCausalLM`, `Qwen3Model`, `Qwen3DecoderLayer` |
| `utils.py` | Shared components: `GatedMLP` (SwiGLU), `RopeAttn` (attention with RoPE) |
| `weight.py` | `load_hf_weight()`: Loads weights from HuggingFace safetensors format |

## Model Architecture

Both Llama and Qwen3 follow the same pattern:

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
ParallelLMHead (logits)
```

## Adding a New Model

1. Create `mymodel.py` with `MyModelForCausalLM(BaseLLMModel)`
2. Implement `__init__()` using layers from `minisgl.layers`
3. Register with `@BaseLLMModel.register("mymodel")` in `__init__.py`
4. Weight loading is automatic via `load_hf_weight()` + name mapping

## Key Dependencies

- **Depends on**: `minisgl.layers`, `minisgl.core`, `transformers`
- **Depended by**: `engine/`, `scheduler/`
