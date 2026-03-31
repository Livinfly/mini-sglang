---
name: add-model
description: Add a new transformer model (e.g., Mistral, Gemma, Phi) to Mini-SGLang. Use when implementing or integrating a new model architecture.
---

## Steps

### 1. Create Model File

Create `python/minisgl/models/<mymodel>.py` following this structure:

```python
from __future__ import annotations
from typing import List
import torch
from minisgl.core import Batch, Context
from minisgl.layers import (
    silu_and_mul, AttentionLayer, RMSNorm,
    VocabParallelEmbedding, ParallelLMHead,
)
from minisgl.models.base import BaseLLMModel
from minisgl.models.config import ModelConfig
from minisgl.models.utils import GatedMLP, RopeAttn


class MyModelDecoderLayer:
    def __init__(self, config: ModelConfig, layer_id: int):
        self.input_layernorm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.self_attn = AttentionLayer(
            rope_attn=RopeAttn(config, layer_id),
            o_proj_size=config.hidden_size,
            has_bias=config.attention_bias,
        )
        self.post_attention_layernorm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.mlp = GatedMLP(config)

    def forward(self, x: torch.Tensor, batch: Batch, ctx: Context) -> torch.Tensor:
        residual = x
        x = self.input_layernorm(x)
        x = self.self_attn(x, batch, ctx)
        x = residual + x
        residual = x
        x = self.post_attention_layernorm(x)
        x = self.mlp(x, batch, ctx)
        x = residual + x
        return x


class MyModel:
    def __init__(self, config: ModelConfig):
        self.embed_tokens = VocabParallelEmbedding(config.vocab_size, config.hidden_size)
        self.layers = [MyModelDecoderLayer(config, i) for i in range(config.num_hidden_layers)]
        self.norm = RMSNorm(config.hidden_size, config.rms_norm_eps)

    def forward(self, input_ids: torch.Tensor, batch: Batch, ctx: Context) -> torch.Tensor:
        x = self.embed_tokens(input_ids)
        for layer in self.layers:
            x = layer(x, batch, ctx)
        x = self.norm(x)
        return x


@BaseLLMModel.register("mymodel")
class MyModelForCausalLM(BaseLLMModel):
    def __init__(self, config: ModelConfig):
        self.model = MyModel(config)
        self.lm_head = ParallelLMHead(config.vocab_size, config.hidden_size, bias=False)

    def forward(self, input_ids: torch.Tensor, batch: Batch, ctx: Context) -> torch.Tensor:
        x = self.model(input_ids, batch, ctx)
        return self.lm_head(x)
```

### 2. Register in `__init__.py`

Add to `python/minisgl/models/__init__.py`:
```python
from .mymodel import MyModelForCausalLM  # noqa: F401
```

### 3. Weight Name Mapping

If HuggingFace weight names differ from internal names, add mapping in `python/minisgl/models/weight.py`.

### 4. Test

```bash
python -m minisgl --model "org/mymodel-hf-name"
```

## Key Reference Files

- `python/minisgl/models/base.py` — `BaseLLMModel` with `@register` decorator
- `python/minisgl/models/config.py` — `ModelConfig` from HuggingFace config
- `python/minisgl/models/utils.py` — `GatedMLP`, `RopeAttn` shared components
- `python/minisgl/layers/` — All building blocks (linear, attention, norm, embedding)
