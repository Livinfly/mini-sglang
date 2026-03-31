# =============================================================================
# misc.py - Miscellaneous Utility Functions
# =============================================================================
#
# This module contains general-purpose utility functions used throughout
# the minisgl codebase:
#
# 1. call_if_main() decorator:
#    - Ensures decorated functions only execute when script is run as main
#    - Useful for test functions and standalone scripts
#    - Usage: @call_if_main() or @call_if_main(discard=False)
#
# 2. Division helpers for tensor parallelism (TP) math:
#    - divide_even(a, b): Exact division (asserts no remainder)
#    - divide_up(a, b): Ceiling division
#    - divide_down(a, b): Floor division
#    - Used for splitting dimensions across TP ranks
#
# 3. UNSET sentinel value:
#    - Singleton sentinel to distinguish "not provided" from None
#    - Usage: def foo(x=UNSET): if x is UNSET: ...
# =============================================================================

from __future__ import annotations


# -----------------------------------------------------------------------------
# Script Execution Decorator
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
# Integer Division Helpers - For TP dimension splitting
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
# Sentinel Value - Distinguish "not provided" from None
# -----------------------------------------------------------------------------
class Unset:
    pass


UNSET = Unset()
