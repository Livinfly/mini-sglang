# =============================================================================
# Package Entry Point
# =============================================================================
# This module serves as the entry point when running the package as a script
# (python -m minisgl). It imports and calls launch_server() to start the
# MiniSGL server with default configuration.

from .server import launch_server

assert __name__ == "__main__"

launch_server()
