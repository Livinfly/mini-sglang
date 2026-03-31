# =============================================================================
# Tokenizer 内部消息类型
# =============================================================================
# 本模块定义了在 tokenizer 进程内部用于路由的消息。
# TokenizeMsg：携带需要分词的文本（来自 API 服务器）
# DetokenizeMsg：携带需要反分词的 token（来自调度器）
# AbortMsg：信号请求中止
# 这些消息使 tokenizer 能够在单个进程中处理分词和反分词，
# 并具有正确的消息路由。

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

from minisgl.core import SamplingParams

from .utils import deserialize_type, serialize_type


@dataclass
class BaseTokenizerMsg:
    @staticmethod
    def encoder(msg: BaseTokenizerMsg) -> Dict:
        return serialize_type(msg)

    @staticmethod
    def decoder(json: Dict) -> BaseTokenizerMsg:
        return deserialize_type(globals(), json)


@dataclass
class BatchTokenizerMsg(BaseTokenizerMsg):
    data: List[BaseTokenizerMsg]


@dataclass
class DetokenizeMsg(BaseTokenizerMsg):
    uid: int
    next_token: int
    finished: bool


@dataclass
class TokenizeMsg(BaseTokenizerMsg):
    uid: int
    text: str | List[Dict[str, str]]
    sampling_params: SamplingParams


@dataclass
class AbortMsg(BaseTokenizerMsg):
    uid: int
