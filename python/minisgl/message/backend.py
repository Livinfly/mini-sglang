# =============================================================================
# Backend Message Types (Tokenizer → Scheduler)
# =============================================================================
# This module defines messages sent from the tokenizer process to the scheduler.
# These messages carry tokenized user requests with input IDs and sampling parameters.
# The BaseBackendMsg provides serialization/deserialization for ZMQ transmission.
# BatchBackendMsg allows multiple messages to be sent together for efficiency.

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import torch
from minisgl.core import SamplingParams

from .utils import deserialize_type, serialize_type


# Base class for all backend messages
# Provides serialization methods for ZMQ transmission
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
