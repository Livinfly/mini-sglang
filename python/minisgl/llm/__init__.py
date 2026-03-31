# =============================================================================
# Offline LLM Inference Module
# =============================================================================
# This module provides the LLM class for offline (non-server) inference.
# It wraps the Scheduler to enable batch text generation without running
# a full API server. Useful for batch processing, testing, and direct
# programmatic access to the language model.

from .llm import LLM

__all__ = ["LLM"]
