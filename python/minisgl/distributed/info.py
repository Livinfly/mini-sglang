# Distributed information and global TP info management.
# Provides DistributedInfo dataclass to store rank and size, and functions
# to set/get global tensor parallelism information.

from __future__ import annotations

from dataclasses import dataclass


# Dataclass storing distributed rank and size information.
# Includes validation and a method to check if this is the primary rank.
@dataclass(frozen=True)
class DistributedInfo:  # should not export from here
    rank: int
    size: int

    def __post_init__(self):
        assert 0 <= self.rank < self.size

    def is_primary(self) -> bool:
        return self.rank == 0


# Global variable storing the tensor parallelism info.
_TP_INFO: DistributedInfo | None = None


# Functions to manage global TP info.
# set_tp_info() initializes the global info, get_tp_info() retrieves it,
# and try_get_tp_info() returns None if not set.
def set_tp_info(rank: int, size: int) -> None:
    global _TP_INFO
    if _TP_INFO is not None:
        raise RuntimeError("TP info has been set")
    _TP_INFO = DistributedInfo(rank, size)


def get_tp_info() -> DistributedInfo:
    if _TP_INFO is None:
        raise RuntimeError("TP info has not been set")
    return _TP_INFO


def try_get_tp_info() -> DistributedInfo | None:
    return _TP_INFO


__all__ = ["DistributedInfo", "set_tp_info", "get_tp_info", "try_get_tp_info"]
