import asyncio
import atexit
import contextlib
import threading
from concurrent.futures import Future
from logging import getLogger
import os
from typing import AsyncIterator, Callable, TextIO
from langchain_core.tools import BaseTool, StructuredTool
from langchain_mcp_adapters.tools import load_mcp_tools
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from hephaestus.logging import init_logger

# This module connects to the MCP servers and emits its logs at import time,
# which happens before `main.py` gets a chance to configure logging. Initialise
# the hephaestus logger here so MCP logs flow through its handlers/formatter. 🪵
init_logger()

logger = getLogger(__name__)

# Dedicated logger for the raw stderr emitted by each MCP server subprocess
# (e.g. the `[firefox-devtools-mcp] ...` lines from the Node process). 🦊
subprocess_logger = getLogger("tools.load_mcps.subprocess")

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
            "1280x720",
            # Exposes the `evaluate_script` tool so the recon node and the
            # ephemeral chatbot tools can read/drive the page via JS. 🧪
            "--enableScript",
            # "--profile-path",
            # "/home/ironmeerkat/tmp/firefox-mcp-profile",
            "--output-file",
            "/home/ironmeerkat/tmp/firefox-mcp-output.log",
        ],
        "env": mcp_env,
    }
}


# A single, long-lived event loop running in its own daemon thread. Every MCP
# session (and therefore the browser it drives) lives on this loop so that all
# tool calls share the exact same session no matter which loop/thread an agent
# happens to invoke them from. 🦊
_loop = asyncio.new_event_loop()
_loop_thread = threading.Thread(
    target=_loop.run_forever,
    name="mcp-session-loop",
    daemon=True,
)
_loop_thread.start()

# Signalling between the import thread and the background session task.
_ready: "Future[list[BaseTool]]" = Future()
_shutdown_event: asyncio.Event | None = None


def _stderr_to_logger(server_name: str) -> tuple[TextIO, Callable[[], None]]:
    """Build a real OS-pipe stderr stream that forwards each line to the logger.

    asyncio's subprocess machinery requires stderr to be a real file descriptor
    (it calls ``.fileno()``), so we can't hand it a logging adapter directly —
    that's exactly what raised ``io.UnsupportedOperation: fileno``. Instead we
    open an actual OS pipe: the write end becomes the subprocess' stderr, while a
    daemon thread drains the read end and routes every line through hephaestus.

    Returns the write stream (to pass as ``errlog``) and a ``stop`` callable that
    tears the pipe + reader thread down once the subprocess is gone.
    """
    read_fd, write_fd = os.pipe()
    write_stream = os.fdopen(write_fd, "w", buffering=1, encoding="utf-8")
    read_stream = os.fdopen(read_fd, "r", encoding="utf-8", errors="replace")

    def _drain() -> None:
        try:
            for line in read_stream:
                line = line.rstrip("\n")
                if line:
                    subprocess_logger.info("🦊 [%s] %s", server_name, line)
        except Exception:
            subprocess_logger.exception(
                "💥 Failed while reading stderr from MCP server '%s'", server_name
            )
        finally:
            read_stream.close()

    thread = threading.Thread(
        target=_drain, name=f"mcp-stderr-{server_name}", daemon=True
    )
    thread.start()

    def _stop() -> None:
        # Closing the write end signals EOF so the reader thread can finish.
        try:
            write_stream.close()
        except Exception:
            subprocess_logger.exception(
                "⚠️ Failed to close stderr pipe for MCP server '%s'", server_name
            )
        thread.join(timeout=2)

    return write_stream, _stop


@contextlib.asynccontextmanager
async def _open_mcp_session(
    server_name: str, config: dict
) -> AsyncIterator[ClientSession]:
    """Open a stdio MCP session whose subprocess stderr is piped to the logger."""
    params = StdioServerParameters(
        command=config["command"],
        args=config.get("args", []),
        env=config.get("env"),
        cwd=config.get("cwd"),
    )
    errlog, stop = _stderr_to_logger(server_name)
    try:
        async with (
            stdio_client(params, errlog=errlog) as (read, write),
            ClientSession(read, write) as session,
        ):
            await session.initialize()
            yield session
    finally:
        stop()


async def _session_main() -> None:
    """Open every MCP session, publish the tools, then idle until shutdown.

    The whole session lifecycle (enter -> serve -> exit) lives inside this one
    task because anyio cancel scopes must be exited in the same task that
    entered them. Closing from a different task is what triggers the
    "exit cancel scope in a different task" error.
    """
    global _shutdown_event
    _shutdown_event = asyncio.Event()
    try:
        async with contextlib.AsyncExitStack() as stack:
            tools: list[BaseTool] = []
            for server_name, server_config in MCP_SERVERS.items():
                session = await stack.enter_async_context(
                    _open_mcp_session(server_name, server_config)
                )
                server_tools = await load_mcp_tools(session)
                logger.info(
                    "🔌 Connected MCP server '%s' with %d tool(s) 🛠️",
                    server_name,
                    len(server_tools),
                )
                tools.extend(server_tools)
            _ready.set_result(tools)
            await _shutdown_event.wait()
            logger.info("👋 Shutting down MCP sessions")
    except Exception as exc:
        if not _ready.done():
            _ready.set_exception(exc)
        else:
            logger.exception("💥 MCP session task crashed")


def _bind_to_loop(tool: BaseTool) -> BaseTool:
    """Wrap a tool so its coroutine always executes on the background loop.

    The underlying MCP stdio streams are bound to ``_loop``; invoking them from
    any other event loop would corrupt the session. This thin wrapper hops every
    call back onto ``_loop`` while letting the caller await it normally.
    """
    original_coroutine = tool.coroutine

    async def _arun(*args, **kwargs):
        future = asyncio.run_coroutine_threadsafe(
            original_coroutine(*args, **kwargs), _loop
        )
        return await asyncio.wrap_future(future)

    return StructuredTool(
        name=tool.name,
        description=tool.description,
        args_schema=tool.args_schema,
        coroutine=_arun,
        response_format=tool.response_format,
        metadata=tool.metadata,
    )


_session_future = asyncio.run_coroutine_threadsafe(_session_main(), _loop)

try:
    _raw_tools = _ready.result()
except Exception:
    logger.exception("💥 Failed to start MCP browser session")
    raise

# Tools that no agent is allowed to use. The screenshot tool is blocked across
# the board so agents can't capture the screen. 🚫📸
BLOCKED_TOOL_NAMES = {"take_screenshot", "screenshot_page"}
BLOCKED_TOOL_NAMES = {}
logger.info(f"🚫 Blocking {BLOCKED_TOOL_NAMES} from all agents 📸")


# Ready-to-bind list. Just `from tools.load_mcps import mcp_tools` and hand it
# straight to `model.bind_tools(mcp_tools)`. ✅
mcp_tools: list[BaseTool] = []
for _tool in _raw_tools:
    if _tool.name in BLOCKED_TOOL_NAMES:
        continue
    mcp_tools.append(_bind_to_loop(_tool))


def _shutdown() -> None:
    if _shutdown_event is None:
        return
    try:
        _loop.call_soon_threadsafe(_shutdown_event.set)
        _session_future.result(timeout=10)
    except Exception:
        logger.exception("⚠️ Error during MCP shutdown")
    finally:
        _loop.call_soon_threadsafe(_loop.stop)


atexit.register(_shutdown)
