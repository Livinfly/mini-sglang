# =============================================================================
# 消息协议定义
# =============================================================================
# 本模块定义了 MiniSGL 中用于进程间通信的消息类型。
# 消息分为三类：
# 1. 后端消息：tokenizer 和 scheduler 之间
# 2. 前端消息：API 服务器和 tokenizer 之间
# 3. Tokenizer 消息：内部 tokenizer 路由
# 每种消息类型都包含通过 encoder/decoder 模式进行的序列化/反序列化。

from .backend import BaseBackendMsg, BatchBackendMsg, ExitMsg, UserMsg
from .frontend import BaseFrontendMsg, BatchFrontendMsg, UserReply
from .tokenizer import BaseTokenizerMsg, BatchTokenizerMsg, DetokenizeMsg, TokenizeMsg

__all__ = [
    "BaseBackendMsg",
    "BatchBackendMsg",
    "ExitMsg",
    "UserMsg",
    "BaseTokenizerMsg",
    "BatchTokenizerMsg",
    "DetokenizeMsg",
    "TokenizeMsg",
    "BaseFrontendMsg",
    "BatchFrontendMsg",
    "UserReply",
]
