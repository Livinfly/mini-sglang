---
name: add-attention-backend
description: Add a new attention backend (e.g., custom CUDA attention kernel) to Mini-SGLang. Use when integrating a new attention implementation with paged KV cache support.
---

## Steps

### 1. Create Backend File

Create `python/minisgl/attention/<mybackend>.py`:

```python
from __future__ import annotations
from dataclasses import dataclass
from typing import TYPE_CHECKING, List
import torch
from minisgl.attention.base import BaseAttnBackend, BaseAttnMetadata
from minisgl.attention.utils import BaseCaptureData, make_positions

if TYPE_CHECKING:
    from minisgl.core import Batch
    from minisgl.kvcache import BaseKVCache
    from minisgl.models import ModelConfig


@dataclass
class MyCaptureData(BaseCaptureData):
    pass


@dataclass
class MyMetadata(BaseAttnMetadata):
    cu_seqlens_k: torch.Tensor
    cu_seqlens_q: torch.Tensor
    cache_seqlens: torch.Tensor
    max_seqlen_k: int
    max_seqlen_q: int
    page_table: torch.Tensor

    def get_last_indices(self, bs: int) -> torch.Tensor:
        return self.cu_seqlens_q[1 : 1 + bs] - 1


class MyBackend(BaseAttnBackend):
    def __init__(self, config: ModelConfig, kvcache: BaseKVCache, page_table: torch.Tensor):
        self.config = config
        self.kvcache = kvcache
        self.page_table = page_table
        self.capture: MyCaptureData | None = None
        self.capture_bs: List[int] = []
        self.scale = config.head_dim ** -0.5

    def forward(self, q, k, v, layer_id, batch):
        metadata = batch.attn_metadata
        assert isinstance(metadata, MyMetadata)
        self.kvcache.store_kv(k, v, batch.out_loc, layer_id)
        # Implement your attention kernel call here
        raise NotImplementedError

    def prepare_metadata(self, batch):
        # Build cu_seqlens, positions, page_table from batch.padded_reqs
        raise NotImplementedError

    def init_capture_graph(self, max_seq_len, bs_list):
        # Allocate CUDA graph capture buffers
        raise NotImplementedError

    def prepare_for_capture(self, batch):
        # Setup batch for CUDA graph capture
        raise NotImplementedError

    def prepare_for_replay(self, batch):
        # Copy actual data into capture buffers for replay
        raise NotImplementedError
```

### 2. Register Backend

Add to `python/minisgl/attention/__init__.py`:
```python
@SUPPORTED_ATTENTION_BACKENDS.register("mybackend")
def create_my_backend(config, kvcache, page_table):
    from .mybackend import MyBackend
    return MyBackend(config, kvcache, page_table)
```

### 3. Test

```bash
python -m minisgl --model "meta-llama/Llama-3.1-8B-Instruct" --attn mybackend
```

## Key Reference Files

- `python/minisgl/attention/base.py` — `BaseAttnBackend`, `BaseAttnMetadata` abstract classes
- `python/minisgl/attention/utils.py` — `BaseCaptureData`, `make_positions()` helpers
- `python/minisgl/attention/__init__.py` — Backend registry and factory
- `python/minisgl/attention/fa.py` — FlashAttention implementation (reference)
- `python/minisgl/attention/fi.py` — FlashInfer implementation (reference)
