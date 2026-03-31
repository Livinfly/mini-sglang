# =============================================================================
# 服务器参数配置
# =============================================================================
# 本模块定义 ServerArgs dataclass，包含 MiniSGL 服务器的所有配置参数。
# 它在 SchedulerConfig 的基础上扩展了服务器专用设置，如 host/port、
# tokenizer 数量和 API 选项。parse_args 函数处理命令行参数解析和验证，
# 将用户输入转换为可用于服务器初始化的 ServerArgs 实例。

from __future__ import annotations

import argparse
import os
from dataclasses import dataclass
from typing import List, Tuple

import torch
from minisgl.distributed import DistributedInfo
from minisgl.scheduler import SchedulerConfig
from minisgl.utils import cached_load_hf_config, init_logger


# =============================================================================
# ServerArgs Dataclass 定义
# =============================================================================
# ServerArgs 继承自 SchedulerConfig，添加服务器专用配置。
# 包含网络设置（host/port）、tokenizer 进程管理和各种用于进程间通信的 ZMQ 地址。
# dataclass 设为 frozen 以确保创建后不可变。


@dataclass(frozen=True)
class ServerArgs(SchedulerConfig):
    server_host: str = "127.0.0.1"
    server_port: int = 1919
    num_tokenizer: int = 0
    silent_output: bool = False

    # Tokenizer 配置属性
    @property
    def share_tokenizer(self) -> bool:
        return self.num_tokenizer == 0

    # ZMQ 进程间通信地址
    @property
    def zmq_frontend_addr(self) -> str:
        return "ipc:///tmp/minisgl_3" + self._unique_suffix

    @property
    def zmq_tokenizer_addr(self) -> str:
        if self.share_tokenizer:
            return self.zmq_detokenizer_addr
        result = "ipc:///tmp/minisgl_4" + self._unique_suffix
        assert result != self.zmq_detokenizer_addr
        return result

    @property
    def tokenizer_create_addr(self) -> bool:
        return self.share_tokenizer

    @property
    def backend_create_detokenizer_link(self) -> bool:
        return not self.share_tokenizer

    @property
    def frontend_create_tokenizer_link(self) -> bool:
        return not self.share_tokenizer

    @property
    def distributed_addr(self) -> str:
        return f"tcp://127.0.0.1:{self.server_port + 1}"


# =============================================================================
# 命令行参数解析
# =============================================================================
# parse_args 函数处理命令行参数并返回 ServerArgs 实例。
# 它处理类型转换、默认值和验证。包含 shell 模式、模型路径扩展
# 和从 HuggingFace 模型配置推断 dtype 的特殊逻辑。


def parse_args(args: List[str], run_shell: bool = False) -> Tuple[ServerArgs, bool]:
    """
    解析命令行参数并返回 EngineConfig。

    Args:
        args: 命令行参数（例如 sys.argv[1:]）

    Returns:
        解析后的 EngineConfig 实例
    """
    from minisgl.attention import validate_backend
    from minisgl.kvcache import SUPPORTED_CACHE_MANAGER

    parser = argparse.ArgumentParser(description="MiniSGL Server Arguments")

    parser.add_argument(
        "--model-path",
        type=str,
        required=True,
        help="模型权重路径。可以是本地文件夹或 HuggingFace repo ID。",
    )

    parser.add_argument(
        "--dtype",
        type=str,
        default="auto",
        choices=["auto", "float16", "bfloat16", "float32"],
        help="模型权重和激活值的数据类型。'auto' 对 FP32/FP16 模型使用 FP16，对 BF16 模型使用 BF16。",
    )

    parser.add_argument(
        "--tensor-parallel-size",
        "--tp-size",
        type=int,
        default=1,
        help="Tensor parallelism 大小。",
    )

    parser.add_argument(
        "--max-running-requests",
        type=int,
        dest="max_running_req",
        default=ServerArgs.max_running_req,
        help="最大运行请求数。",
    )

    parser.add_argument(
        "--max-seq-len-override",
        type=int,
        default=ServerArgs.max_seq_len_override,
        help="最大序列长度覆盖值。",
    )

    parser.add_argument(
        "--memory-ratio",
        type=float,
        default=ServerArgs.memory_ratio,
        help="用于 KV cache 的 GPU 内存比例。",
    )

    assert ServerArgs.use_dummy_weight == False
    parser.add_argument(
        "--dummy-weight",
        action="store_true",
        dest="use_dummy_weight",
        help="使用 dummy 权重进行测试。",
    )

    assert ServerArgs.use_pynccl == True
    parser.add_argument(
        "--disable-pynccl",
        action="store_false",
        dest="use_pynccl",
        help="禁用 PyNCCL tensor parallelism。",
    )

    parser.add_argument(
        "--host",
        type=str,
        dest="server_host",
        default=ServerArgs.server_host,
        help="服务器的 host 地址。",
    )

    parser.add_argument(
        "--port",
        type=int,
        dest="server_port",
        default=ServerArgs.server_port,
        help="服务器监听的端口号。",
    )

    parser.add_argument(
        "--cuda-graph-max-bs",
        "--graph",
        type=int,
        default=ServerArgs.cuda_graph_max_bs,
        help="CUDA graph 捕获的最大批次大小。None 表示根据 GPU 内存自动调整。",
    )

    parser.add_argument(
        "--num-tokenizer",
        "--tokenizer-count",
        type=int,
        default=ServerArgs.num_tokenizer,
        help="要启动的 tokenizer 进程数量。0 表示 tokenizer 与 detokenizer 共享。",
    )

    parser.add_argument(
        "--max-prefill-length",
        "--max-extend-length",
        type=int,
        dest="max_extend_tokens",
        default=ServerArgs.max_extend_tokens,
        help="Chunk Prefill 的最大分块大小（以 token 为单位）。",
    )

    parser.add_argument(
        "--num-pages",
        "--num-tokens",
        dest="num_page_override",
        type=int,
        default=ServerArgs.num_page_override,
        help="设置 KVCache 的最大页数。",
    )

    parser.add_argument(
        "--attention-backend",
        "--attn",
        type=validate_backend,
        default=ServerArgs.attention_backend,
        help="使用的 attention 后端。如果指定了两个后端，第一个用于 prefill，第二个用于 decode。",
    )

    parser.add_argument(
        "--cache-type",
        type=str,
        default=ServerArgs.cache_type,
        choices=SUPPORTED_CACHE_MANAGER.supported_names(),
        help="KV 缓存管理策略。",
    )

    parser.add_argument(
        "--shell-mode",
        action="store_true",
        help="以 shell 模式运行服务器。",
    )

    # 解析参数
    kwargs = parser.parse_args(args).__dict__.copy()

    # 解析部分参数
    run_shell |= kwargs.pop("shell_mode")
    if run_shell:
        kwargs["cuda_graph_max_bs"] = 1
        kwargs["max_running_req"] = 1
        kwargs["silent_output"] = True

    if kwargs["model_path"].startswith("~"):
        kwargs["model_path"] = os.path.expanduser(kwargs["model_path"])

    DTYPE_MAP = {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }
    if (dtype_str := kwargs["dtype"]) != "auto":
        kwargs["dtype"] = DTYPE_MAP[dtype_str]
    else:
        dtype_or_str = cached_load_hf_config(kwargs["model_path"]).dtype
        if isinstance(dtype_or_str, str):
            kwargs["dtype"] = DTYPE_MAP[dtype_or_str]
        else:
            kwargs["dtype"] = dtype_or_str

    kwargs["tp_info"] = DistributedInfo(0, kwargs["tensor_parallel_size"])
    del kwargs["tensor_parallel_size"]

    result = ServerArgs(**kwargs)
    logger = init_logger(__name__)
    logger.info(f"Parsed arguments:\n{result}")
    return result, run_shell
