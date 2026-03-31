# =============================================================================
# mp.py - ZMQ-based Message Queues for Inter-Process Communication (IPC)
# =============================================================================
#
# This module provides ZMQ-based message queues for inter-process communication
# in a distributed inference system. It supports two communication patterns:
#
# 1. Push/Pull (Point-to-Point):
#    - ZmqPushQueue/ZmqPullQueue: Synchronous unidirectional data flow
#    - ZmqAsyncPushQueue/ZmqAsyncPullQueue: Async versions
#    - Used for: tokenized requests between tokenizer and scheduler
#
# 2. Pub/Sub (Broadcast):
#    - ZmqPubQueue/ZmqSubQueue: One-to-many broadcast pattern
#    - Used for: broadcasting model outputs or control signals
#
# All queues use msgpack for serialization and support generic type parameters.
#
# Usage:
#   # Push/Pull pattern
#   sender = ZmqPushQueue(addr="tcp://*:5555", create=True, encoder=my_encoder)
#   receiver = ZmqPullQueue(addr="tcp://localhost:5555", create=False, decoder=my_decoder)
#
#   # Pub/Sub pattern
#   publisher = ZmqPubQueue(addr="tcp://*:5556", create=True, encoder=my_encoder)
#   subscriber = ZmqSubQueue(addr="tcp://localhost:5556", create=False, decoder=my_decoder)
#
# Typical usage in minisgl:
#   - server/ -> tokenizer: Push/Pull for request routing
#   - tokenizer/ -> scheduler: Push/Pull for tokenized batches
#   - scheduler/ -> workers: Pub/Sub for broadcast signals
# =============================================================================

from __future__ import annotations

from typing import Callable, Dict, Generic, TypeVar

import msgpack
import zmq
import zmq.asyncio

T = TypeVar("T")

# -----------------------------------------------------------------------------
# Synchronous Push Queue - Point-to-point sender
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
# Asynchronous Push Queue - Async point-to-point sender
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
# Synchronous Pull Queue - Point-to-point receiver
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
# Asynchronous Pull Queue - Async point-to-point receiver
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
# Publish Queue - One-to-many broadcaster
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
# Subscribe Queue - Broadcast receiver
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
