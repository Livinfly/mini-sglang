# =============================================================================
# 前端消息类型 (Tokenizer → API Server)
# =============================================================================
# 本模块定义了从 tokenizer 进程发送回 API 服务器的消息。
# 这些消息携带反分词后的文本响应，用于流式传输给客户端。
# UserReply 包含增量文本输出和完成状态。
# BatchFrontendMsg 允许将多个回复一起发送。

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

from .utils import deserialize_type, serialize_type


@dataclass
class BaseFrontendMsg:
    @staticmethod
    def encoder(msg: BaseFrontendMsg) -> Dict:
        return serialize_type(msg)

    @staticmethod
    def decoder(json: Dict) -> BaseFrontendMsg:
        return deserialize_type(globals(), json)


@dataclass
class BatchFrontendMsg(BaseFrontendMsg):
    data: List[BaseFrontendMsg]


@dataclass
class UserReply(BaseFrontendMsg):
    uid: int
    incremental_output: str
    finished: bool
