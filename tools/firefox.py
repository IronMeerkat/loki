import os
from logging import getLogger

from langchain_core.tools import BaseTool

from hephaestus.toolsets import MCPToolset

logger = getLogger(__name__)

uid = os.getuid()

mcp_env = {
    **os.environ,
    "DISPLAY": os.environ.get("DISPLAY") or ":0",
    "XDG_RUNTIME_DIR": os.environ.get("XDG_RUNTIME_DIR") or f"/run/user/{uid}",
    "TMPDIR": "/home/ironmeerkat/tmp/firefox-mcp-tmp",

    # Optional if using native Wayland:
    # "MOZ_ENABLE_WAYLAND": "1",
    # "WAYLAND_DISPLAY": os.environ.get("WAYLAND_DISPLAY", "wayland-0"),
}

MCP_SERVERS = {
    "firefox": {
        "transport": "stdio",
        "command": "npx",
        "args": [
            "-y",
            "@mozilla/firefox-devtools-mcp-moz@latest",
            "--viewport",
            "1920x1080",
            "--enableScript",
            "--output-file",
            "/home/ironmeerkat/tmp/firefox-mcp-output.log",
        ],
        "env": mcp_env,
        "emoji": "🦊",
    }
}


firefox_mcp = MCPToolset(MCP_SERVERS, logger_name=__name__)
