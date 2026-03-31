# =============================================================================
# 服务器启动编排
# =============================================================================
# 本模块提供启动 MiniSGL 服务器的主入口点。
# launch_server() 函数协调多个进程的启动：
# - 每个 tensor parallel rank 的 Scheduler 进程
# - 用于请求 tokenize 的 Tokenizer 进程
# - 用于响应 detokenize 的 Detokenizer 进程
# - 用于处理 HTTP 请求的 API 服务器进程
# 使用 spawn 方法的多进程并管理进程间同步。

from __future__ import annotations

import logging
import multiprocessing as mp
import sys
from dataclasses import replace
from typing import TYPE_CHECKING

from minisgl.distributed import DistributedInfo
from minisgl.utils import init_logger

if TYPE_CHECKING:
    from .args import ServerArgs


# =============================================================================
# Scheduler 进程入口点
# =============================================================================
# 此函数在每个 tensor parallel rank 的独立进程中运行。
# 它使用给定配置初始化 Scheduler，与其他 rank 同步，然后进入主调度循环。
# 进程在准备就绪后通过队列发送确认，并处理优雅关闭。


def _run_scheduler(args: ServerArgs, ack_queue: mp.Queue[str]) -> None:
    import torch
    from minisgl.scheduler import Scheduler

    with torch.inference_mode():
        scheduler = Scheduler(args)
        scheduler.sync_all_ranks()

        if args.tp_info.is_primary():
            ack_queue.put("Scheduler is ready")

        if args.silent_output:
            logging.disable(logging.INFO)

        try:
            scheduler.run_forever()
        except KeyboardInterrupt:
            logger = init_logger(__name__)
            if scheduler.tp_info.is_primary():
                print()  # 在 ^C 后输出干净的换行
                logger.info("Scheduler exiting gracefully...")
            scheduler.shutdown()


# =============================================================================
# 主服务器启动函数
# =============================================================================
# 这是启动 MiniSGL 服务器的主入口点。它：
# 1. 将命令行参数解析为 ServerArgs
# 2. 定义启动所有子进程（schedulers、tokenizers）的函数
# 3. 启动 API 服务器，API 服务器将调用子进程启动器
# 4. 处理用于交互式聊天的 shell 模式
# 该函数协调整个多进程服务器启动序列。


def launch_server(run_shell: bool = False) -> None:
    from .api_server import run_api_server
    from .args import parse_args

    server_args, run_shell = parse_args(sys.argv[1:], run_shell)
    logger = init_logger(__name__, "initializer")

    # =========================================================================
    # 子进程初始化函数
    # =========================================================================
    # 此嵌套函数由 API 服务器调用以启动所有工作进程。
    # 使用多进程 spawn：
    # - Scheduler 进程（每个 tensor parallel rank 一个）
    # - Detokenizer 进程（单个进程用于响应 detokenize）
    # - Tokenizer 进程（可配置数量用于请求 tokenize）
    # 使用确认队列等待所有进程准备就绪。

    def start_subprocess() -> None:
        import multiprocessing as mp

        from minisgl.tokenizer import tokenize_worker

        mp.set_start_method("spawn", force=True)

        world_size = server_args.tp_info.size
        # 一个用于接收子进程确认的多进程队列
        # 以保证所有子进程已准备就绪
        ack_queue: mp.Queue[str] = mp.Queue()

        for i in range(world_size):
            new_args = replace(
                server_args,
                tp_info=DistributedInfo(i, world_size),
            )
            mp.Process(
                target=_run_scheduler,
                args=(new_args, ack_queue),
                daemon=False,
                name=f"minisgl-TP{i}-scheduler",
            ).start()

        num_tokenizers = server_args.num_tokenizer
        # DeTokenizer，仅 1 个
        mp.Process(
            target=tokenize_worker,
            kwargs={
                "tokenizer_path": server_args.model_path,
                "addr": server_args.zmq_detokenizer_addr,
                "backend_addr": server_args.zmq_backend_addr,
                "frontend_addr": server_args.zmq_frontend_addr,
                "local_bs": 1,
                "create": server_args.tokenizer_create_addr,
                "tokenizer_id": num_tokenizers,
                "ack_queue": ack_queue,
            },
            daemon=False,
            name="minisgl-detokenizer-0",
        ).start()
        for i in range(num_tokenizers):
            mp.Process(
                target=tokenize_worker,
                kwargs={
                    "tokenizer_path": server_args.model_path,
                    "addr": server_args.zmq_tokenizer_addr,
                    "backend_addr": server_args.zmq_backend_addr,
                    "frontend_addr": server_args.zmq_frontend_addr,
                    "local_bs": 1,
                    "create": server_args.tokenizer_create_addr,
                    "tokenizer_id": i,
                    "ack_queue": ack_queue,
                },
                daemon=False,
                name=f"minisgl-tokenizer-{i}",
            ).start()

        # 等待所有工作进程的确认：
        # - world_size 个 scheduler（但只有主 rank 发送确认）
        # - num_tokenizers 个 tokenizer
        # - 1 个 detokenizer
        # 预期总确认数：1 + num_tokenizers + 1 = num_tokenizers + 2
        for _ in range(num_tokenizers + 2):
            logger.info(ack_queue.get())

    run_api_server(server_args, start_subprocess, run_shell=run_shell)


if __name__ == "__main__":
    launch_server()
