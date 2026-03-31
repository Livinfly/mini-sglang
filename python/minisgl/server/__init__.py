# =============================================================================
# Server Module Initialization
# =============================================================================
# This module provides the main entry point for launching the MiniSGL server.
# It re-exports the `launch_server` function from the launch module, which
# orchestrates the startup of tokenizer, scheduler, and detokenizer processes.
# The server implements an OpenAI-compatible API for language model inference.

from .launch import launch_server

__all__ = ["launch_server"]
