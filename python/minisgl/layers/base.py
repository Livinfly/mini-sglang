# =============================================================================
# base.py - Base Layer Classes for MiniSGLang
# =============================================================================
# This file defines the fundamental base classes for all neural network layers
# in the MiniSGLang framework. These base classes provide:
#   - BaseOP: Abstract base class for all layers with parameter management
#   - StateLessOP: Base class for layers without learnable parameters
#   - OPList: Container for sequential composition of layers
#
# Tensor Parallelism Strategy:
#   This file provides the foundation for tensor parallelism by defining
#   state dict management that supports distributed parameter loading.
#   Subclasses implement specific TP strategies for different layer types.
# =============================================================================

from __future__ import annotations

from abc import abstractmethod
from typing import Any, Dict, Generic, List, TypeAlias, TypeVar

import torch

_STATE_DICT: TypeAlias = Dict[str, torch.Tensor]


# =============================================================================
# Utility Functions
# =============================================================================


def _concat_prefix(prefix: str, name: str) -> str:
    return f"{prefix}.{name}" if prefix else name


# =============================================================================
# BaseOP - Abstract Base Class for All Layers
# =============================================================================
# BaseOP is the abstract base class for all neural network layers in MiniSGLang.
# It provides:
#   - Abstract forward() method that must be implemented by subclasses
#   - state_dict() for collecting learnable parameters (tensors)
#   - load_state_dict() for loading parameters with shape/dtype validation
#   - Automatic recursive state dict management for nested layers
# =============================================================================


class BaseOP:
    @abstractmethod
    def forward(self, *args: Any, **kwargs: Any) -> Any: ...

    def state_dict(self, *, prefix: str = "", result: _STATE_DICT | None = None) -> _STATE_DICT:
        result = result if result is not None else {}

        for name, param in self.__dict__.items():
            if name.startswith("_"):
                continue
            if isinstance(param, torch.Tensor):
                result[_concat_prefix(prefix, name)] = param
            elif isinstance(param, BaseOP):
                param.state_dict(prefix=_concat_prefix(prefix, name), result=result)

        return result

    def load_state_dict(
        self,
        state_dict: _STATE_DICT,
        *,
        prefix: str = "",
        _internal: bool = False,
    ) -> None:
        for name, param in self.__dict__.items():
            if name.startswith("_"):
                continue
            if isinstance(param, torch.Tensor):
                item = state_dict.pop(_concat_prefix(prefix, name))
                assert isinstance(item, torch.Tensor)
                assert param.shape == item.shape and param.dtype == item.dtype
                setattr(self, name, item)
            elif isinstance(param, BaseOP):
                param.load_state_dict(
                    state_dict, prefix=_concat_prefix(prefix, name), _internal=True
                )
        if not _internal and state_dict:
            raise RuntimeError(f"Unexpected keys in state_dict: {list(state_dict.keys())}")


# =============================================================================
# StateLessOP - Base Class for Layers Without Learnable Parameters
# =============================================================================
# StateLessOP is used for layers that do not have learnable parameters.
# Examples include attention mechanisms, activation functions, and custom ops.
# It overrides state_dict() and load_state_dict() to return empty state dicts.
# =============================================================================


class StateLessOP(BaseOP):
    def __init__(self):
        super().__init__()

    def load_state_dict(
        self,
        state_dict: _STATE_DICT,
        *,
        prefix: str = "",
        _internal: bool = False,
    ) -> None:
        if not _internal and state_dict:
            _ = prefix
            raise RuntimeError(f"Unexpected keys in state_dict: {list(state_dict.keys())}")

    def state_dict(self, *, prefix: str = "", result: _STATE_DICT | None = None) -> _STATE_DICT:
        _ = prefix
        return result if result is not None else {}


T = TypeVar("T", bound=BaseOP)


# =============================================================================
# OPList - Container for Sequential Composition of Layers
# =============================================================================
# OPList provides a way to group multiple layers into a sequential list.
# It supports generic typing for type-safe layer composition.
# State dict operations iterate through all contained layers in order.
# =============================================================================


class OPList(BaseOP, Generic[T]):
    def __init__(self, ops: List[T]):
        super().__init__()
        self.op_list = ops

    def state_dict(self, *, prefix: str = "", result: _STATE_DICT | None = None) -> _STATE_DICT:
        result = result if result is not None else {}
        for i, op in enumerate(self.op_list):
            op.state_dict(prefix=_concat_prefix(prefix, str(i)), result=result)
        return result

    def load_state_dict(
        self,
        state_dict: _STATE_DICT,
        *,
        prefix: str = "",
        _internal: bool = False,
    ) -> None:
        for i, op in enumerate(self.op_list):
            op.load_state_dict(state_dict, prefix=_concat_prefix(prefix, str(i)), _internal=True)
        if not _internal and state_dict:
            raise RuntimeError(f"Unexpected keys in state_dict: {list(state_dict.keys())}")
