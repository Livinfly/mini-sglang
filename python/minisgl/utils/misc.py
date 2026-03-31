# =============================================================================
# misc.py - 杂项实用函数
# =============================================================================
#
# 本模块包含在整个 minisgl 代码库中使用的通用实用函数：
#
# 1. call_if_main() 装饰器：
#    - 确保装饰的函数仅在脚本作为主程序运行时执行
#    - 对于测试函数和独立脚本很有用
#    - 用法：@call_if_main() 或 @call_if_main(discard=False)
#
# 2. 用于张量并行 (TP) 计算的除法辅助函数：
#    - divide_even(a, b)：整除（断言无余数）
#    - divide_up(a, b)：向上取整除法
#    - divide_down(a, b)：向下取整除法
#    - 用于在 TP ranks 之间拆分维度
#
# 3. UNSET 哨兵值：
#    - 单例哨兵值，用于区分 "未提供" 和 None
#    - 用法：def foo(x=UNSET): if x is UNSET: ...
# =============================================================================

from __future__ import annotations


# -----------------------------------------------------------------------------
# 脚本执行装饰器
# -----------------------------------------------------------------------------
def call_if_main(name: str = "__main__", discard: bool | None = None):
    """Decorator to ensure a function will call when the script is run as main."""
    if name != "__main__":
        discard = False if discard is None else discard
        if discard:
            return lambda _: None
        else:
            return lambda f: f
    else:
        discard = True if discard is None else discard
        if discard:
            return lambda f: (f() or True) and None
        else:
            return lambda f: (f() and None) or f


# -----------------------------------------------------------------------------
# 整数除法辅助函数 - 用于 TP 维度拆分
# -----------------------------------------------------------------------------
def divide_even(a: int, b: int) -> int:
    """Divides two integers"""
    assert a % b == 0, f"{a = } must be divisible by {b = }"
    return a // b


def divide_up(a: int, b: int) -> int:
    """Divides two integers, rounding up"""
    return (a + b - 1) // b


def divide_down(a: int, b: int) -> int:
    """Divides two integers, rounding down"""
    return a // b


# -----------------------------------------------------------------------------
# 哨兵值 - 区分 "未提供" 与 None
# -----------------------------------------------------------------------------
class Unset:
    pass


UNSET = Unset()
