# =============================================================================
# 文本 Tokenize 管理器
# =============================================================================
# 本模块实现 TokenizeManager 类，使用 HuggingFace tokenizer 将文本提示
# 转换为 token ID。支持纯文本和聊天消息格式（使用 apply_chat_template）。
# tokenize 后的输出以 PyTorch 张量形式返回，供调度器下游处理。

from __future__ import annotations

from typing import TYPE_CHECKING, List

import torch
from minisgl.message import TokenizeMsg

if TYPE_CHECKING:
    from transformers import LlamaTokenizer


# Tokenize 管理器类
# 使用 HuggingFace tokenizer 处理文本提示到 token ID 的转换
# 支持纯文本和聊天消息格式
class TokenizeManager:
    def __init__(self, tokenizer: LlamaTokenizer) -> None:
        self.tokenizer = tokenizer

    def tokenize(self, msgs: List[TokenizeMsg]) -> List[torch.Tensor]:
        results: List[torch.Tensor] = []
        # TODO: 批量 tokenize
        for msg in msgs:
            if isinstance(msg.text, list):
                prompt = self.tokenizer.apply_chat_template(
                    msg.text,
                    tokenize=False,
                    add_generation_prompt=True,
                )
                assert isinstance(prompt, str)
            else:
                prompt = msg.text
            input_ids: torch.Tensor = (  # type: ignore
                self.tokenizer.encode(prompt, return_tensors="pt")
            )
            results.append(input_ids.view(-1).to(torch.int32))
        return results
