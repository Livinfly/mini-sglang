# =============================================================================
# registry.py - 可插拔后端的通用注册表
# =============================================================================
#
# 本模块提供了一个通用的 Registry[T] 类，用于注册和检索可插拔后端实现。
# 它使用装饰器模式来允许干净地注册命名组件。
#
# 关键特性：
#   - 类型安全的泛型注册表 (Registry[T])
#   - 基于装饰器的注册：@registry.register("name")
#   - 字典式访问：registry["name"]
#   - 重复注册检测并提供清晰的错误信息
#
# 在 minisgl 中的用法：
#   - attention/: 注册 attention 后端（FlashAttention, FlashInfer）
#   - kvcache/: 注册 KV cache 实现（RadixCache 等）
#   - 允许通过配置在运行时选择后端
#
# 示例：
#   attention_registry = Registry("attention backend")
#
#   @attention_registry.register("flash_attn")
#   class FlashAttentionBackend:
#       ...
#
#   backend = attention_registry["flash_attn"]
# =============================================================================

from typing import Callable, Generic, List, TypeVar

T = TypeVar("T")


# -----------------------------------------------------------------------------
# 通用注册表实现
# -----------------------------------------------------------------------------
class Registry(Generic[T]):
    def __init__(self, type: str):
        self._registry = {}
        self._type = type

    def register(self, name: str) -> Callable[[T], None]:
        if name in self._registry:
            raise KeyError(f"{self._type} '{name}' is already registered.")

        def decorator(item: T) -> None:
            self._registry[name] = item

        return decorator

    def __getitem__(self, name: str) -> T:
        if name not in self._registry:
            raise KeyError(f"Unsupported {self._type}: {name}")
        return self._registry[name]

    def supported_names(self) -> List[str]:
        return list(self._registry.keys())
