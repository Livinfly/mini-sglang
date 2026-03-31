# Environment variable management for MiniSGLang.
# This module provides a type-safe, declarative way to manage environment variables
# with the MINISGL_ prefix. It uses descriptor classes to automatically read and parse
# environment variables, supporting various types (int, float, bool, memory sizes).
# The singleton pattern ensures consistent access across the codebase.
# Used by: attention/fi.py (FLASHINFER_USE_TENSOR_CORES),
# scheduler/scheduler.py (DISABLE_OVERLAP_SCHEDULING),
# kernel/pynccl.py (PYNCCL_MAX_BUFFER_SIZE).

from __future__ import annotations

import os
from functools import partial
from typing import Callable, Generic, TypeVar

# Base class for environment variable descriptors.
# Provides interface for initialization from environment variables.


class BaseEnv:
    def _init(self, name: str) -> None:
        raise NotImplementedError


# Type variable for generic environment variable types.
T = TypeVar("T")


# Generic descriptor class that reads from os.getenv.
# Stores a value of type T and a conversion function to parse string values.
# The _init method reads the environment variable and applies the conversion function.
class EnvVar(BaseEnv, Generic[T]):
    def __init__(self, default_value: T, fn: Callable[[str], T]):
        self.value = default_value
        self.fn = fn
        super().__init__()

    def _init(self, name: str) -> None:
        env_value = os.getenv(name)
        if env_value is not None:
            try:
                self.value = self.fn(env_value)
            except Exception:
                pass

    def __bool__(self):
        return self.value

    def __str__(self):
        return str(self.value)


# Conversion function for boolean environment variables.
# Accepts "1", "true", "yes" (case-insensitive) as truthy values.
_TO_BOOL = lambda x: x.lower() in ("1", "true", "yes")


# Parse memory size strings (e.g., "1G", "512M", "1024K") to bytes.
# Supports suffixes: K (KiB), M (MiB), G (GiB), B (bytes).
# Returns integer number of bytes.
def _PARSE_MEM_BYTES(mem: str) -> int:
    mem = mem.strip().upper()
    if not mem[-1].isalpha():
        return int(mem)
    if mem.endswith("B"):
        mem = mem[:-1]
    UNIT_MAP = {"K": 1024, "M": 1024**2, "G": 1024**3}
    return int(float(mem[:-1]) * UNIT_MAP[mem[-1]])


# Prefix for all MiniSGLang environment variables.
MINISGL_ENV_PREFIX = "MINISGL_"
# Convenience partial functions for common environment variable types.
EnvInt = partial(EnvVar[int], fn=int)
EnvFloat = partial(EnvVar[float], fn=float)
EnvBool = partial(EnvVar[bool], fn=_TO_BOOL)
EnvOption = partial(EnvVar[bool | None], fn=_TO_BOOL, default_value=None)
EnvMem = partial(EnvVar[int], fn=_PARSE_MEM_BYTES)


# Singleton class that manages all environment variables.
# Automatically initializes all Env* fields during construction.
# Uses the singleton pattern to ensure consistent access across the codebase.
class EnvClassSingleton:
    _instance: EnvClassSingleton | None = None

    # Shell configuration variables.
    # These control shell behavior and user interface settings.
    # shell
    SHELL_MAX_TOKENS = EnvInt(2048)
    SHELL_TOP_K = EnvInt(-1)
    SHELL_TOP_P = EnvFloat(1.0)
    SHELL_TEMPERATURE = EnvFloat(0.6)

    # Backend runtime configuration variables.
    # These control backend execution and performance settings.
    # backend runtime
    FLASHINFER_USE_TENSOR_CORES = EnvOption()
    DISABLE_OVERLAP_SCHEDULING = EnvBool(False)
    PYNCCL_MAX_BUFFER_SIZE = EnvMem(1024**3)

    # Singleton implementation: ensures only one instance exists.
    def __new__(cls):
        # single instance
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    # Initialize all environment variables by reading from os.getenv.
    # Iterates through all class attributes, skipping private ones (starting with _).
    # Each Env* attribute is initialized with its corresponding environment variable.
    def __init__(self) -> None:
        for attr_name in dir(self):
            if attr_name.startswith("_"):
                continue
            attr_value = getattr(self, attr_name)
            assert isinstance(attr_value, BaseEnv)
            attr_value._init(f"{MINISGL_ENV_PREFIX}{attr_name}")


# Global singleton instance for accessing environment variables.
# Use ENV.VARIABLE_NAME to access any environment variable.
ENV = EnvClassSingleton()
