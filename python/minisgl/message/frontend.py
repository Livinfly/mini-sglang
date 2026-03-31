# =============================================================================
# Frontend Message Types (Tokenizer → API Server)
# =============================================================================
# This module defines messages sent from the tokenizer process back to the API server.
# These messages carry detokenized text responses for streaming to clients.
# UserReply contains incremental text output and completion status.
# BatchFrontendMsg allows multiple replies to be sent together.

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
