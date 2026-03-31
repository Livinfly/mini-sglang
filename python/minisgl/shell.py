# =============================================================================
# Interactive Chat Shell Entry Point
# =============================================================================
# This module provides a command-line entry point for interactive chat.
# It launches the server in shell mode, which provides a command-line
# interface for conversational AI with the language model.

from .server import launch_server

if __name__ == "__main__":
    launch_server(run_shell=True)
