# =============================================================================
# Text Tokenization Manager
# =============================================================================
# This module implements the TokenizeManager class, which converts text prompts
# into token IDs using a HuggingFace tokenizer. It supports both raw text and
# chat message formats (using apply_chat_template). The tokenized output is
# returned as PyTorch tensors for downstream processing by the scheduler.

from __future__ import annotations

from typing import TYPE_CHECKING, List

import torch
from minisgl.message import TokenizeMsg

if TYPE_CHECKING:
    from transformers import LlamaTokenizer


# Tokenization manager class
# Handles conversion of text prompts to token IDs using HuggingFace tokenizer
# Supports both plain text and chat message formats
class TokenizeManager:
    def __init__(self, tokenizer: LlamaTokenizer) -> None:
        self.tokenizer = tokenizer

    def tokenize(self, msgs: List[TokenizeMsg]) -> List[torch.Tensor]:
        results: List[torch.Tensor] = []
        # TODO: batch tokenization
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
