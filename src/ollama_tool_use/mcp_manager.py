from __future__ import annotations

import logging
from contextlib import AsyncExitStack

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from ollama_tool_use.config import ServerConfig
from ollama_tool_use.tool_converter import mcp_tool_to_openai

log = logging.getLogger(__name__)


class MCPManager:
    """Manages MCP server connections, tool discovery, and tool invocation."""

    def __init__(self) -> None:
        self._sessions: dict[str, ClientSession] = {}
        self._exit_stacks: list[AsyncExitStack] = []
        # namespaced_tool_name -> (original_tool_name, session)
        self._tool_registry: dict[str, tuple[str, ClientSession]] = {}

    async def connect_all(self, servers: dict[str, ServerConfig]) -> None:
        """Connect to every configured MCP server via stdio transport."""
        for name, cfg in servers.items():
            log.debug("Connecting to MCP server %r: %s %s", name, cfg.command, cfg.args)
            stack = AsyncExitStack()
            self._exit_stacks.append(stack)

            params = StdioServerParameters(
                command=cfg.command,
                args=cfg.args,
                env=cfg.env if cfg.env else None,
            )
            read_stream, write_stream = await stack.enter_async_context(
                stdio_client(params)
            )
            session = await stack.enter_async_context(
                ClientSession(read_stream, write_stream)
            )
            await session.initialize()
            self._sessions[name] = session
            log.debug("Connected to MCP server %r", name)

    async def discover_tools(self) -> list[dict]:
        """Discover tools from all connected servers.

        Returns a list of OpenAI function-calling format tool definitions.
        """
        all_tools: list[dict] = []
        for server_name, session in self._sessions.items():
            response = await session.list_tools()
            for tool in response.tools:
                openai_tool = mcp_tool_to_openai(tool, server_name)
                namespaced = openai_tool["function"]["name"]
                self._tool_registry[namespaced] = (tool.name, session)
                all_tools.append(openai_tool)
                log.debug("Registered tool %r from server %r", namespaced, server_name)
        return all_tools

    async def call_tool(self, namespaced_name: str, arguments: dict) -> str:
        """Execute a tool call via the appropriate MCP session.

        Returns the concatenated text content of the result.
        """
        if namespaced_name not in self._tool_registry:
            return f"Error: unknown tool '{namespaced_name}'"

        original_name, session = self._tool_registry[namespaced_name]
        log.debug("Calling tool %r (original: %r) with args: %s", namespaced_name, original_name, arguments)

        result = await session.call_tool(original_name, arguments=arguments)

        texts: list[str] = []
        for item in result.content:
            if hasattr(item, "text"):
                texts.append(item.text)
        return "\n".join(texts) if texts else "(no output)"

    async def cleanup(self) -> None:
        """Close all MCP server connections."""
        for stack in reversed(self._exit_stacks):
            await stack.aclose()
        self._exit_stacks.clear()
        self._sessions.clear()
        self._tool_registry.clear()
