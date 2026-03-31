# MiniSGLang 的环境变量管理。
# 本模块提供了一种类型安全、声明式的方式来管理以 MINISGL_ 为前缀的环境变量。
# 它使用描述符类自动读取和解析环境变量，支持多种类型（int、float、bool、内存大小）。
# 单例模式确保在整个代码库中的一致访问。
# 使用者：attention/fi.py (FLASHINFER_USE_TENSOR_CORES)，
# scheduler/scheduler.py (DISABLE_OVERLAP_SCHEDULING)，
# kernel/pynccl.py (PYNCCL_MAX_BUFFER_SIZE)。

from __future__ import annotations

import os
from functools import partial
from typing import Callable, Generic, TypeVar

# 环境变量描述符的基类。
# 提供从环境变量初始化的接口。


class BaseEnv:
    def _init(self, name: str) -> None:
        raise NotImplementedError


# 用于泛型环境变量类型的类型变量。
T = TypeVar("T")


# 从 os.getenv 读取的泛型描述符类。
# 存储类型 T 的值以及解析字符串值的转换函数。
# _init 方法读取环境变量并应用转换函数。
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


# 布尔环境变量的转换函数。
# 接受 "1"、"true"、"yes"（不区分大小写）作为真值。
_TO_BOOL = lambda x: x.lower() in ("1", "true", "yes")


# 解析内存大小字符串（例如 "1G"、"512M"、"1024K"）为字节。
# 支持后缀：K (KiB)、M (MiB)、G (GiB)、B (bytes)。
# 返回整数字节数。
def _PARSE_MEM_BYTES(mem: str) -> int:
    mem = mem.strip().upper()
    if not mem[-1].isalpha():
        return int(mem)
    if mem.endswith("B"):
        mem = mem[:-1]
    UNIT_MAP = {"K": 1024, "M": 1024**2, "G": 1024**3}
    return int(float(mem[:-1]) * UNIT_MAP[mem[-1]])


# 所有 MiniSGLang 环境变量的前缀。
MINISGL_ENV_PREFIX = "MINISGL_"
# 常用环境变量类型的便捷偏函数。
EnvInt = partial(EnvVar[int], fn=int)
EnvFloat = partial(EnvVar[float], fn=float)
EnvBool = partial(EnvVar[bool], fn=_TO_BOOL)
EnvOption = partial(EnvVar[bool | None], fn=_TO_BOOL, default_value=None)
EnvMem = partial(EnvVar[int], fn=_PARSE_MEM_BYTES)


# 管理所有环境变量的单例类。
# 在构造期间自动初始化所有 Env* 字段。
# 使用单例模式确保在整个代码库中的一致访问。
class EnvClassSingleton:
    _instance: EnvClassSingleton | None = None

    # Shell 配置变量。
    # 这些控制 shell 行为和用户界面设置。
    # shell
    SHELL_MAX_TOKENS = EnvInt(2048)
    SHELL_TOP_K = EnvInt(-1)
    SHELL_TOP_P = EnvFloat(1.0)
    SHELL_TEMPERATURE = EnvFloat(0.6)

    # 后端运行时配置变量。
    # 这些控制后端执行和性能设置。
    # backend runtime
    FLASHINFER_USE_TENSOR_CORES = EnvOption()
    DISABLE_OVERLAP_SCHEDULING = EnvBool(False)
    PYNCCL_MAX_BUFFER_SIZE = EnvMem(1024**3)

    # 单例实现：确保仅存在一个实例。
    def __new__(cls):
        # 单例实例
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    # 通过读取 os.getenv 初始化所有环境变量。
    # 遍历所有类属性，跳过私有属性（以下划线 _ 开头）。
    # 每个 Env* 属性都使用其对应的环境变量进行初始化。
    def __init__(self) -> None:
        for attr_name in dir(self):
            if attr_name.startswith("_"):
                continue
            attr_value = getattr(self, attr_name)
            assert isinstance(attr_value, BaseEnv)
            attr_value._init(f"{MINISGL_ENV_PREFIX}{attr_name}")


# 用于访问环境变量的全局单例实例。
# 使用 ENV.VARIABLE_NAME 访问任何环境变量。
ENV = EnvClassSingleton()
