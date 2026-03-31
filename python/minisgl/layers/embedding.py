# =============================================================================
# embedding.py - MiniSGLang 的并行嵌入和语言模型头
# =============================================================================
# 本文件为语言模型实现了张量并行嵌入层。
#
# 关键组件：
#   - VocabParallelEmbedding: 跨 TP ranks 拆分词汇表
#   - ParallelLMHead: 语言模型头，使用 all_gather 收集 logits
#
# 张量并行策略：
#   - 词汇表维度跨 TP ranks 拆分（每个 rank 拥有 vocab_size/tp_size 个 token）
#   - 每个 rank 仅处理其词汇范围内的索引
#   - all_reduce 组合来自所有 rank 的部分嵌入
#   - 对于 LM head：all_gather 收集来自所有 rank 的完整 logits
# =============================================================================

from __future__ import annotations

from typing import Dict

import torch
import torch.nn.functional as F
from minisgl.core import get_global_ctx
from minisgl.distributed import DistributedCommunicator, get_tp_info
from minisgl.utils import divide_up, nvtx_annotate

from .base import BaseOP


# =============================================================================
# VocabParallelEmbedding - 词汇表并行嵌入层
# =============================================================================
# 跨 TP ranks 拆分词汇表维度，以实现高效的嵌入查找。
# 每个 TP rank 负责词汇表 token 的一个连续子集。
#
# 张量并行策略：
#   - 词汇表拆分：vocab_size 除以 tp_size（向上取整）
#   - 每个 rank 存储其词汇子集的嵌入权重
#   - 超出 rank 范围的索引被屏蔽
#   - all_reduce 组合来自所有 rank 的嵌入
#   - 使用 NVTX 注解分析嵌入计算
# =============================================================================


class VocabParallelEmbedding(BaseOP):
    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
    ):
        super().__init__()
        tp_info = get_tp_info()
        tp_rank = tp_info.rank
        self.tp_size = tp_info.size
        self.num_embeddings = num_embeddings
        self.num_embeddings_tp = divide_up(num_embeddings, self.tp_size)
        start_idx = self.num_embeddings_tp * tp_rank
        finish_idx = min(start_idx + self.num_embeddings_tp, num_embeddings)
        self.vocab_range = (start_idx, finish_idx - start_idx)
        self.weight = torch.empty(self.num_embeddings_tp, embedding_dim)
        self._comm = DistributedCommunicator()

    @nvtx_annotate("Embedding")
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        from minisgl.kernel import indexing

        y = indexing(
            weights=self.weight,
            indices=x,
            vocab_range=self.vocab_range if self.tp_size > 1 else None,
        )

        return self._comm.all_reduce(y) if self.tp_size > 1 else y


# =============================================================================
# ParallelLMHead - 带 logit 分布的语言模型头
# =============================================================================
# 用于下一个 token 预测的语言模型头，计算 logits。
# 支持绑定嵌入（与输入嵌入层共享权重）。
#
# 张量并行策略：
#   - 在 rank 的词汇子集上本地计算 logits
#   - all_gather 收集来自所有 rank 的 logits
#   - 对于 batch_size=1：直接拼接 logits
#   - 对于 batch_size>1：沿词汇维度重塑并拼接
#   - 最终输出截断为实际 vocab_size（不包括填充）
# =============================================================================


class ParallelLMHead(VocabParallelEmbedding):
    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
        bias: bool = False,
        tie_word_embeddings: bool = False,
        tied_embedding: VocabParallelEmbedding | None = None,
    ):
        super().__init__(num_embeddings, embedding_dim)
        self.bias = torch.empty(self.num_embeddings_tp) if bias else None
        self.tied_embedding = tied_embedding
        assert (tied_embedding is not None) == tie_word_embeddings

    def load_state_dict(
        self,
        state_dict: Dict[str, torch.Tensor],
        *,
        prefix: str = "",
        _internal: bool = False,
    ) -> None:
        if not self.tied_embedding:
            return super().load_state_dict(state_dict, prefix=prefix, _internal=_internal)
        else:
            # 如果存在则弹出 lm_head.weights 和 lm_head.bias
            possible_weight = f"{prefix}.weight"
            possible_bias = f"{prefix}.bias"
            if possible_weight in state_dict:
                state_dict.pop(possible_weight)
            if possible_bias in state_dict:
                state_dict.pop(possible_bias)

    def state_dict(
        self,
        *,
        prefix: str = "",
        result: Dict[str, torch.Tensor] | None = None,
    ) -> Dict[str, torch.Tensor]:
        if not self.tied_embedding:
            return super().state_dict(prefix=prefix, result=result)
        return {} if result is None else result

    @nvtx_annotate("LMHead")
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        ctx = get_global_ctx()
        batch = ctx.batch
        bs = batch.size
        if batch.is_prefill:
            indices = batch.attn_metadata.get_last_indices(bs)
            x = x[indices].contiguous()
            del indices

        module = self.tied_embedding or self
        logits = F.linear(x, module.weight, self.bias)
        if self.tp_size == 1:
            return logits
        input_shape = logits.shape
        output_tensor = self._comm.all_gather(logits)

        if bs == 1:
            return output_tensor.view(1, -1)[:, : self.num_embeddings]

        output_tensor = output_tensor.view((self.tp_size,) + input_shape)
        output_tensor = output_tensor.movedim(0, -1)
        output_tensor = output_tensor.reshape(input_shape[:1] + (self.tp_size * input_shape[1],))
        return output_tensor[:, : self.num_embeddings]
