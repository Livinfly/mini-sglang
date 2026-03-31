# =============================================================================
# 后端消息类型 (Tokenizer → Scheduler)
# =============================================================================
# 本模块定义了从 tokenizer 进程发送到 scheduler 的消息。
# 这些消息携带分词后的用户请求，包含 input IDs 和采样参数。
# BaseBackendMsg 为 ZMQ 传输提供序列化/反序列化。
# BatchBackendMsg 允许将多个消息一起发送以提高效率。

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import torch
from minisgl.core import SamplingParams

from .utils import deserialize_type, serialize_type


# 所有后端消息的基类
# 为 ZMQ 传输提供序列化方法
@dataclass
class BaseBackendMsg:
    def encoder(self) -> Dict:
        return serialize_type(self)

    @staticmethod
    def decoder(json: Dict) -> BaseBackendMsg:
        return deserialize_type(globals(), json)


@dataclass
class BatchBackendMsg(BaseBackendMsg):
    data: List[BaseBackendMsg]


@dataclass
class ExitMsg(BaseBackendMsg):
    pass


@dataclass
class UserMsg(BaseBackendMsg):
    uid: int
    input_ids: torch.Tensor  # CPU 1D int32 tensor
    sampling_params: SamplingParams
