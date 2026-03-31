# =============================================================================
# logger.py - 用于多 GPU 训练/推理的 Rank 感知彩色日志记录器
# =============================================================================
#
# 本模块提供了一个为分布式多 GPU 环境设计的 rank 感知日志系统。关键特性：
#
# 1. 使用 ANSI 码为不同日志级别提供彩色输出
# 2. Rank 感知日志：默认只在 rank 0 记录（通过 *_rank0 方法）
# 3. SGLang 风格的时间戳格式：[YYYY-MM-DD|HH:MM:SS|rank=X]
# 4. 在日志前缀中包含 PID 和 TP rank
#
# 用法：
#   from minisgl.utils import init_logger
#   logger = init_logger(__name__)
#   logger.info("普通日志")          # 在所有 rank 上记录
#   logger.info_rank0("仅 rank0")    # 仅在 rank 0 上记录
#
# 环境变量：
#   LOG_LEVEL: 设置日志级别 (DEBUG/INFO/WARNING/ERROR/CRITICAL)
#   LOG_PID: 在日志中包含 PID (1/true/yes)
# =============================================================================

from __future__ import annotations

from functools import partial
from typing import TYPE_CHECKING

_LOG_LEVEL = None


# -----------------------------------------------------------------------------
# 日志记录器初始化
# -----------------------------------------------------------------------------
def init_logger(
    name: str,
    suffix: str = "",
    *,
    strip_file: bool = True,
    level: str | None = None,
    use_pid: bool | None = None,
    use_tp_rank: bool | None = None,
):
    """Initialize the logger for the module with colors and pretty formatting."""
    import logging
    import os
    import sys

    global _LOG_LEVEL
    if _LOG_LEVEL is None:
        LEVEL_MAP = {
            "DEBUG": logging.DEBUG,
            "INFO": logging.INFO,
            "WARNING": logging.WARNING,
            "ERROR": logging.ERROR,
            "CRITICAL": logging.CRITICAL,
        }

        level = level or os.getenv("LOG_LEVEL", "").upper()
        _LOG_LEVEL = LEVEL_MAP.get(level, logging.INFO)

    if strip_file:
        suffix = os.path.basename(suffix)

    if suffix:
        suffix = f"|{suffix}"

    if use_pid is None:
        use_pid = os.getenv("LOG_PID", "0").lower() in ("1", "true", "yes")

    if use_pid:
        pid = os.getpid()
        suffix = f"|pid={pid}{suffix}"

    tp_info = None

    # -----------------------------------------------------------------------------
    # 颜色格式化器 - ANSI 彩色日志输出
    # -----------------------------------------------------------------------------
    class ColorFormatter(logging.Formatter):
        """Formatter with colors and pretty output"""

        # ANSI 颜色代码
        COLORS = {
            "DEBUG": "\033[36m",  # Cyan
            "INFO": "\033[32m",  # Green
            "WARNING": "\033[33m",  # Yellow
            "ERROR": "\033[31m",  # Red
            "CRITICAL": "\033[35m",  # Magenta
        }
        RESET = "\033[0m"
        BOLD = "\033[1m"

        def format(self, record):
            from minisgl.distributed import try_get_tp_info

            # 格式化时间戳，类似 SGLang：[YYYY-MM-DD|HH:MM:SS|pid=1234]
            timestamp = self.formatTime(record, "[%Y-%m-%d|%H:%M:%S{suffix}]")
            nonlocal tp_info
            tp_info = tp_info or try_get_tp_info()
            if tp_info is not None and use_tp_rank is not False:
                real_suffix = f"{suffix}|core|rank={tp_info.rank}"
            else:
                real_suffix = suffix
            timestamp = timestamp.format(suffix=real_suffix)

            # 获取日志级别的颜色
            level_color = self.COLORS.get(record.levelname, "")

            # 格式化消息
            colored_level = f"{level_color}{record.levelname:<8}{self.RESET}"
            message = record.getMessage()

            # 美化格式：[时间戳] 级别 消息
            return f"{self.BOLD}{timestamp}{self.RESET} {colored_level} {message}"

    logger = logging.getLogger(name)
    logger.setLevel(_LOG_LEVEL)

    # 清除现有处理程序以避免重复
    logger.handlers.clear()

    handler = logging.StreamHandler(sys.stdout)
    formatter = ColorFormatter()
    handler.setFormatter(formatter)
    logger.addHandler(handler)

    # 防止传播到根日志记录器
    logger.propagate = False

    # -----------------------------------------------------------------------------
    # Rank-0 日志方法 - 仅在主 rank 上记录
    # -----------------------------------------------------------------------------
    def _call_rank0(msg, *args, _which, **kwargs):
        from minisgl.distributed import get_tp_info

        nonlocal tp_info
        tp_info = tp_info or get_tp_info()
        assert tp_info is not None, "TP info not set yet"
        if tp_info.is_primary():
            getattr(logger, _which)(msg, *args, **kwargs)

    if TYPE_CHECKING:

        class WrapperLogger(logging.Logger):
            """Custom logger to handle the color formatter."""

            def info_rank0(self, msg, *args, **kwargs): ...
            def warning_rank0(self, msg, *args, **kwargs): ...
            def debug_rank0(self, msg, *args, **kwargs): ...
            def critical_rank0(self, msg, *args, **kwargs): ...

        return WrapperLogger(name)
    else:
        logger.info_rank0 = partial(_call_rank0, _which="info")
        logger.debug_rank0 = partial(_call_rank0, _which="debug")
        logger.critical_rank0 = partial(_call_rank0, _which="critical")
        logger.warning_rank0 = partial(_call_rank0, _which="warning")
        return logger
