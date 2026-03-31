# Attention 后端注册表和工厂模块。
# 本模块提供一个 attention 后端注册表和一个工厂函数，用于根据配置和硬件能力创建 attention 后端实例。
# 它支持多个后端，包括 FlashAttention (fa) 和 FlashInfer (fi)，
# 并可以将它们组合成 HybridBackend 用于不同的 prefill/decode 阶段。

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol

import torch
from minisgl.utils import Registry, init_logger, is_sm90_supported, is_sm100_supported

from .base import BaseAttnBackend, BaseAttnMetadata, HybridBackend

if TYPE_CHECKING:
    from minisgl.kvcache import BaseKVCache
    from minisgl.models import ModelConfig

logger = init_logger(__name__)


# 后端创建者协议和注册表。
# 定义后端创建函数的接口和存储它们的注册表。
class BackendCreator(Protocol):
    def __call__(
        self, config: ModelConfig, kvcache: BaseKVCache, page_table: torch.Tensor
    ) -> BaseAttnBackend: ...


SUPPORTED_ATTENTION_BACKENDS = Registry[BackendCreator]("Attention Backend")


# 基于 GPU 架构的自动后端解析。
# 根据计算能力选择最佳后端 (fa, fi 或 hybrid)。
def resolve_auto_backend(config: ModelConfig) -> str:
    """Determine the best attention backend based on the GPU architecture and model."""
    if is_sm100_supported():  # blackwell
        return "fi"
    elif is_sm90_supported():  # hopper
        return "fa,fi"
    else:  # pre-hopper
        return "fi"


@SUPPORTED_ATTENTION_BACKENDS.register("fi")
def create_fi_backend(config: ModelConfig, kvcache: BaseKVCache, page_table: torch.Tensor):
    from .fi import FlashInferBackend

    return FlashInferBackend(config, kvcache, page_table)


@SUPPORTED_ATTENTION_BACKENDS.register("fa")
def create_fa_backend(config: ModelConfig, kvcache: BaseKVCache, page_table: torch.Tensor):
    from .fa import FlashAttentionBackend

    return FlashAttentionBackend(config, kvcache, page_table)


# 后端验证。
# 确保请求的后端受支持且格式正确。
def validate_backend(backend: str):
    if backend != "auto":
        required_backends = backend.split(",") if "," in backend else [backend]
        supported = SUPPORTED_ATTENTION_BACKENDS.supported_names()
        for b in required_backends:
            if b not in supported:
                from argparse import ArgumentTypeError

                raise ArgumentTypeError(
                    f"Unsupported attention backend: {b}. Supported backends: {supported}"
                )
    return backend


# 后端工厂。
# 创建适当的 attention 后端实例，包括混合配置。
def create_attention_backend(
    backend: str,
    config: ModelConfig,
    kvcache: BaseKVCache,
    page_table: torch.Tensor,
) -> BaseAttnBackend:
    if backend == "auto":
        backend = resolve_auto_backend(config)
        logger.info(f"Auto-selected attention backend: {backend}")

    if "," in backend:
        assert backend.count(",") == 1, "Only one comma is allowed in hybrid backend"
        p_backend, d_backend = backend.split(",", 1)
        if p_backend != d_backend:
            logger.info(f"Using hybrid attention backend: prefill={p_backend}, decode={d_backend}")
            p_backend = create_attention_backend(p_backend, config, kvcache, page_table)
            d_backend = create_attention_backend(d_backend, config, kvcache, page_table)
            return HybridBackend(p_backend, d_backend)
        backend = p_backend  # both are the same, fall through to single backend
        logger.warning(f"P/D attention backends are the same: {backend}, using single backend.")

    return SUPPORTED_ATTENTION_BACKENDS[backend](config, kvcache, page_table)


__all__ = [
    "BaseAttnMetadata",
    "BaseAttnBackend",
    "create_attention_backend",
    "SUPPORTED_ATTENTION_BACKENDS",
    "validate_backend",
]
