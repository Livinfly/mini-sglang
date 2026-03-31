# =============================================================================
# Tokenizer 模块初始化
# =============================================================================
# 本模块提供 tokenizer/detokenizer 工作进程。重新导出 tokenize_worker 函数，
# 该函数作为独立进程运行，处理文本的 tokenize 和 detokenize，
# 连接 API 服务器和调度器。

from .server import tokenize_worker

__all__ = ["tokenize_worker"]
