# =============================================================================
# Server 模块初始化
# =============================================================================
# 本模块提供启动 MiniSGL 服务器的主入口点。
# 从 launch 模块重新导出 `launch_server` 函数，该函数编排 tokenizer、
# scheduler 和 detokenizer 进程的启动。
# 服务器实现了兼容 OpenAI API 的语言模型推理接口。

from .launch import launch_server

__all__ = ["launch_server"]
