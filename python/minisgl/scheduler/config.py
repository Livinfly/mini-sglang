###############################################################################
# config.py — Scheduler Configuration
#
# Defines SchedulerConfig, the central configuration dataclass for the
# scheduler subsystem. It extends EngineConfig (which already carries model
# path, tensor-parallel info, max_running_req, etc.) and adds scheduler-
# specific fields.
#
# Key fields:
#   max_extend_tokens  – maximum number of new tokens the scheduler may
#                        process in a single forward pass (controls both
#                        prefill chunking and decode batching).
#   cache_type         – prefix-cache backend type (e.g. "radix").
#   offline_mode       – when True, disables ZMQ networking (used for
#                        unit-testing / offline evaluation).
#
# Networking (ZMQ IPC addresses):
#   zmq_backend_addr             – tokenizer → scheduler  (pull)
#   zmq_detokenizer_addr         – scheduler → detokenizer (push)
#   zmq_scheduler_broadcast_addr – rank-0 → other ranks    (pub/sub)
#
# All addresses use a PID-based suffix so that multiple instances on the
# same host do not collide.
###############################################################################

from __future__ import annotations

from dataclasses import dataclass, field

from minisgl.engine import EngineConfig


# ---------------------------------------------------------------------------
# Helper: generate a unique suffix per process so IPC sockets don't clash.
# ---------------------------------------------------------------------------
def _get_pid_suffix() -> str:
    import os

    return f".pid={os.getpid()}"


# ---------------------------------------------------------------------------
# SchedulerConfig — extends EngineConfig with scheduler-level settings.
# frozen=True makes instances immutable after creation (hashable / safe).
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class SchedulerConfig(EngineConfig):
    # ---- Scheduler-specific fields ----
    max_extend_tokens: int = 8192  # max tokens per forward pass
    cache_type: str = "radix"  # prefix-cache backend type
    offline_mode: bool = False  # disable ZMQ when True

    # ---- Networking ----
    # Per-process unique suffix appended to ZMQ socket paths.
    _unique_suffix: str = field(default_factory=_get_pid_suffix)

    @property
    def zmq_backend_addr(self) -> str:
        """IPC address: tokenizer pushes messages to the scheduler here."""
        return "ipc:///tmp/minisgl_0" + self._unique_suffix

    @property
    def zmq_detokenizer_addr(self) -> str:
        """IPC address: scheduler pushes results to the detokenizer here."""
        return "ipc:///tmp/minisgl_1" + self._unique_suffix

    @property
    def zmq_scheduler_broadcast_addr(self) -> str:
        """IPC address: rank-0 broadcasts received messages to other TP ranks."""
        return "ipc:///tmp/minisgl_2" + self._unique_suffix

    # ---- Derived / convenience properties ----
    @property
    def max_forward_len(self) -> int:
        """Alias for max_extend_tokens; used by the engine layer."""
        return self.max_extend_tokens

    @property
    def backend_create_detokenizer_link(self) -> bool:
        """Whether the backend should create the detokenizer ZMQ link."""
        return True
