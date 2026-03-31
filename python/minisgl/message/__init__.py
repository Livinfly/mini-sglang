# =============================================================================
# Message Protocol Definitions
# =============================================================================
# This module defines the message types used for inter-process communication
# in MiniSGL. Messages are organized into three categories:
# 1. Backend messages: between tokenizer and scheduler
# 2. Frontend messages: between API server and tokenizer
# 3. Tokenizer messages: internal tokenizer routing
# Each message type includes serialization/deserialization via the encoder/decoder pattern.

from .backend import BaseBackendMsg, BatchBackendMsg, ExitMsg, UserMsg
from .frontend import BaseFrontendMsg, BatchFrontendMsg, UserReply
from .tokenizer import BaseTokenizerMsg, BatchTokenizerMsg, DetokenizeMsg, TokenizeMsg

__all__ = [
    "BaseBackendMsg",
    "BatchBackendMsg",
    "ExitMsg",
    "UserMsg",
    "BaseTokenizerMsg",
    "BatchTokenizerMsg",
    "DetokenizeMsg",
    "TokenizeMsg",
    "BaseFrontendMsg",
    "BatchFrontendMsg",
    "UserReply",
]
