"""Start the MCP server, or print the settings that connect Claude to it.

    python -m mcp_server
    python -m mcp_server --print-config
"""

import argparse
import json
import os
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def client_config():
    return {
        "mcpServers": {
            "finresearch": {
                # Not resolved: the real path would skip the virtual
                # environment and its packages.
                "command": sys.executable,
                "args": ["-m", "mcp_server"],
                "env": {"PYTHONPATH": str(ROOT)},
            }
        }
    }


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m mcp_server")
    parser.add_argument(
        "--print-config",
        action="store_true",
        help="print the settings for the Claude desktop app",
    )
    if parser.parse_args(argv).print_config:
        print(json.dumps(client_config(), indent=2))
        return

    # Data paths are relative, and Claude starts servers elsewhere.
    os.chdir(ROOT)
    from mcp_server.server import create_server

    create_server().run()


if __name__ == "__main__":
    main()
