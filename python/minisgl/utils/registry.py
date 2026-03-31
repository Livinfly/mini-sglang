# =============================================================================
# registry.py - Generic Registry for Pluggable Backends
# =============================================================================
#
# This module provides a generic Registry[T] class for registering and
# retrieving pluggable backend implementations. It uses a decorator pattern
# to allow clean registration of named components.
#
# Key features:
#   - Type-safe generic registry (Registry[T])
#   - Decorator-based registration: @registry.register("name")
#   - Dictionary-style access: registry["name"]
#   - Duplicate registration detection with clear error messages
#
# Usage in minisgl:
#   - attention/: Registers attention backends (FlashAttention, FlashInfer)
#   - kvcache/: Registers KV cache implementations (RadixCache, etc.)
#   - Allows runtime selection of backends via configuration
#
# Example:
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
# Generic Registry Implementation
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
