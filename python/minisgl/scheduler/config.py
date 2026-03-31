###############################################################################
# config.py — 调度器配置
#
# 定义 SchedulerConfig，调度器子系统的核心配置 dataclass。
# 它继承自 EngineConfig（已包含模型路径、tensor-parallel 信息、max_running_req 等），
# 并添加调度器专用字段。
#
# 关键字段：
#   max_extend_tokens  – 调度器在单次前向传播中可处理的最大新 token 数量
#                        （控制 prefill 分块和 decode 批处理）。
#   cache_type         – prefix-cache 后端类型（例如 "radix"）。
#   offline_mode       – 为 True 时禁用 ZMQ 网络（用于单元测试 / 离线评估）。
#
# 网络通信（ZMQ IPC 地址）：
#   zmq_backend_addr             – tokenizer → scheduler  (pull)
#   zmq_detokenizer_addr         – scheduler → detokenizer (push)
#   zmq_scheduler_broadcast_addr – rank-0 → other ranks    (pub/sub)
#
# 所有地址使用基于 PID 的后缀，确保同一主机上的多个实例不会冲突。
###############################################################################

from __future__ import annotations

from dataclasses import dataclass, field

from minisgl.engine import EngineConfig


# ---------------------------------------------------------------------------
# 辅助函数：为每个进程生成唯一后缀，避免 IPC socket 冲突。
# ---------------------------------------------------------------------------
def _get_pid_suffix() -> str:
    import os

    return f".pid={os.getpid()}"


# ---------------------------------------------------------------------------
# SchedulerConfig — 继承 EngineConfig，添加调度器级别的设置。
# frozen=True 使实例创建后不可变（可哈希 / 安全）。
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class SchedulerConfig(EngineConfig):
    # ---- 调度器专用字段 ----
    max_extend_tokens: int = 8192  # 单次前向传播的最大 token 数
    cache_type: str = "radix"  # prefix-cache 后端类型
    offline_mode: bool = False  # 为 True 时禁用 ZMQ

    # ---- 网络通信 ----
    # 每个进程追加到 ZMQ socket 路径的唯一后缀。
    _unique_suffix: str = field(default_factory=_get_pid_suffix)

    @property
    def zmq_backend_addr(self) -> str:
        """IPC 地址：tokenizer 将消息推送到此处给 scheduler。"""
        return "ipc:///tmp/minisgl_0" + self._unique_suffix

    @property
    def zmq_detokenizer_addr(self) -> str:
        """IPC 地址：scheduler 将结果推送到此处给 detokenizer。"""
        return "ipc:///tmp/minisgl_1" + self._unique_suffix

    @property
    def zmq_scheduler_broadcast_addr(self) -> str:
        """IPC 地址：rank-0 将接收到的消息广播给其他 TP rank。"""
        return "ipc:///tmp/minisgl_2" + self._unique_suffix

    # ---- 派生 / 便捷属性 ----
    @property
    def max_forward_len(self) -> int:
        """max_extend_tokens 的别名；供 engine 层使用。"""
        return self.max_extend_tokens

    @property
    def backend_create_detokenizer_link(self) -> bool:
        """后端是否应创建 detokenizer ZMQ 连接。"""
        return True
