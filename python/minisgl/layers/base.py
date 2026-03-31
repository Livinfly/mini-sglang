# =============================================================================
# base.py - MiniSGLang 的基础层类
# =============================================================================
# 本文件定义了 MiniSGLang 框架中所有神经网络层的基本基类。
# 这些基类提供：
#   - BaseOP: 所有层的抽象基类，具有参数管理功能
#   - StateLessOP: 无可学习参数的层的基类
#   - OPList: 用于层顺序组合的容器
#
# 张量并行策略：
#   本文件通过定义支持分布式参数加载的状态字典管理，为张量并行提供基础。
#   子类为不同层类型实现特定的 TP 策略。
# =============================================================================

from __future__ import annotations

from abc import abstractmethod
from typing import Any, Dict, Generic, List, TypeAlias, TypeVar

import torch

_STATE_DICT: TypeAlias = Dict[str, torch.Tensor]


# =============================================================================
# 实用函数
# =============================================================================


def _concat_prefix(prefix: str, name: str) -> str:
    return f"{prefix}.{name}" if prefix else name


# =============================================================================
# BaseOP - 所有层的抽象基类
# =============================================================================
# BaseOP 是 MiniSGLang 中所有神经网络层的抽象基类。
# 它提供：
#   - 必须由子类实现的抽象 forward() 方法
#   - 用于收集可学习参数（张量）的 state_dict()
#   - 用于加载参数并验证形状/数据类型的 load_state_dict()
#   - 嵌套层的自动递归状态字典管理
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
# StateLessOP - 无可学习参数层的基类
# =============================================================================
# StateLessOP 用于没有可学习参数的层。
# 例如注意力机制、激活函数和自定义操作。
# 它重写了 state_dict() 和 load_state_dict() 以返回空状态字典。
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
# OPList - 用于层顺序组合的容器
# =============================================================================
# OPList 提供了一种将多个层分组为顺序列表的方式。
# 它支持泛型类型，用于类型安全的层组合。
# 状态字典操作按顺序遍历所有包含的层。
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
