# =============================================================================
# mp.py - 基于 ZMQ 的进程间通信 (IPC) 消息队列
# =============================================================================
#
# 本模块为分布式推理系统中的进程间通信提供基于 ZMQ 的消息队列。
# 它支持两种通信模式：
#
# 1. Push/Pull（点对点）：
#    - ZmqPushQueue/ZmqPullQueue：同步单向数据流
#    - ZmqAsyncPushQueue/ZmqAsyncPullQueue：异步版本
#    - 用于：tokenizer 和 scheduler 之间的分词请求
#
# 2. Pub/Sub（广播）：
#    - ZmqPubQueue/ZmqSubQueue：一对多广播模式
#    - 用于：广播模型输出或控制信号
#
# 所有队列使用 msgpack 进行序列化，并支持泛型类型参数。
#
# 用法：
#   # Push/Pull 模式
#   sender = ZmqPushQueue(addr="tcp://*:5555", create=True, encoder=my_encoder)
#   receiver = ZmqPullQueue(addr="tcp://localhost:5555", create=False, decoder=my_decoder)
#
#   # Pub/Sub 模式
#   publisher = ZmqPubQueue(addr="tcp://*:5556", create=True, encoder=my_encoder)
#   subscriber = ZmqSubQueue(addr="tcp://localhost:5556", create=False, decoder=my_decoder)
#
# 在 minisgl 中的典型用法：
#   - server/ -> tokenizer: Push/Pull 用于请求路由
#   - tokenizer/ -> scheduler: Push/Pull 用于分词后的 batch
#   - scheduler/ -> workers: Pub/Sub 用于广播信号
# =============================================================================

from __future__ import annotations

from typing import Callable, Dict, Generic, TypeVar

import msgpack
import zmq
import zmq.asyncio

T = TypeVar("T")

# -----------------------------------------------------------------------------
# 同步 Push 队列 - 点对点发送方
# -----------------------------------------------------------------------------


class ZmqPushQueue(Generic[T]):
    def __init__(
        self,
        addr: str,
        create: bool,
        encoder: Callable[[T], Dict],
    ):
        self.context = zmq.Context()
        self.socket = self.context.socket(zmq.PUSH)
        self.socket.bind(addr) if create else self.socket.connect(addr)
        self.encoder = encoder

    def put(self, obj: T):
        event = msgpack.packb(self.encoder(obj), use_bin_type=True)
        self.socket.send(event, copy=False)

    def stop(self):
        self.socket.close()
        self.context.term()


# -----------------------------------------------------------------------------
# 异步 Push 队列 - 异步点对点发送方
# -----------------------------------------------------------------------------
class ZmqAsyncPushQueue(Generic[T]):
    def __init__(
        self,
        addr: str,
        create: bool,
        encoder: Callable[[T], Dict],
    ):
        self.context = zmq.asyncio.Context()
        self.socket = self.context.socket(zmq.PUSH)
        self.socket.bind(addr) if create else self.socket.connect(addr)
        self.encoder = encoder

    async def put(self, obj: T):
        event = msgpack.packb(self.encoder(obj), use_bin_type=True)
        await self.socket.send(event, copy=False)

    def stop(self):
        self.socket.close()
        self.context.term()


# -----------------------------------------------------------------------------
# 同步 Pull 队列 - 点对点接收方
# -----------------------------------------------------------------------------
class ZmqPullQueue(Generic[T]):
    def __init__(
        self,
        addr: str,
        create: bool,
        decoder: Callable[[Dict], T],
    ):
        self.context = zmq.Context()
        self.socket = self.context.socket(zmq.PULL)
        self.socket.bind(addr) if create else self.socket.connect(addr)
        self.decoder = decoder

    def get(self) -> T:
        event = self.socket.recv()
        return self.decoder(msgpack.unpackb(event, raw=False))

    def get_raw(self) -> bytes:
        return self.socket.recv()

    def decode(self, raw: bytes) -> T:
        return self.decoder(msgpack.unpackb(raw, raw=False))

    def empty(self) -> bool:
        return self.socket.poll(timeout=0) == 0

    def stop(self):
        self.socket.close()
        self.context.term()


# -----------------------------------------------------------------------------
# 异步 Pull 队列 - 异步点对点接收方
# -----------------------------------------------------------------------------
class ZmqAsyncPullQueue(Generic[T]):
    def __init__(
        self,
        addr: str,
        create: bool,
        decoder: Callable[[Dict], T],
    ):
        self.context = zmq.asyncio.Context()
        self.socket = self.context.socket(zmq.PULL)
        self.socket.bind(addr) if create else self.socket.connect(addr)
        self.decoder = decoder

    async def get(self) -> T:
        event = await self.socket.recv()
        return self.decoder(msgpack.unpackb(event, raw=False))

    def stop(self):
        self.socket.close()
        self.context.term()


# -----------------------------------------------------------------------------
# 发布队列 - 一对多广播方
# -----------------------------------------------------------------------------
class ZmqPubQueue(Generic[T]):
    def __init__(
        self,
        addr: str,
        create: bool,
        encoder: Callable[[T], Dict],
    ):
        self.context = zmq.Context()
        self.socket = self.context.socket(zmq.PUB)
        self.socket.bind(addr) if create else self.socket.connect(addr)
        self.encoder = encoder

    def put_raw(self, raw: bytes):
        self.socket.send(raw, copy=False)

    def put(self, obj: T):
        event = msgpack.packb(self.encoder(obj), use_bin_type=True)
        self.socket.send(event, copy=False)

    def stop(self):
        self.socket.close()
        self.context.term()


# -----------------------------------------------------------------------------
# 订阅队列 - 广播接收方
# -----------------------------------------------------------------------------
class ZmqSubQueue(Generic[T]):
    def __init__(
        self,
        addr: str,
        create: bool,
        decoder: Callable[[Dict], T],
    ):
        self.context = zmq.Context()
        self.socket = self.context.socket(zmq.SUB)
        self.socket.bind(addr) if create else self.socket.connect(addr)
        self.socket.setsockopt_string(zmq.SUBSCRIBE, "")
        self.decoder = decoder

    def get(self) -> T:
        event = self.socket.recv()
        return self.decoder(msgpack.unpackb(event, raw=False))

    def empty(self) -> bool:
        return self.socket.poll(timeout=0) == 0

    def stop(self):
        self.socket.close()
        self.context.term()
