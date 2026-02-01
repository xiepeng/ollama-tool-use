from __future__ import annotations

from mcp.types import Tool as MCPTool

SEPARATOR = "__"


def mcp_tool_to_openai(tool: MCPTool, server_name: str) -> dict:
    """Convert an MCP Tool to OpenAI function-calling format.

    Tool names are namespaced as ``{server_name}__{tool_name}`` to avoid
    collisions when multiple MCP servers expose identically-named tools.
    """
    return {
        "type": "function",
        "function": {
            "name": f"{server_name}{SEPARATOR}{tool.name}",
            "description": tool.description or "",
            "parameters": tool.inputSchema,
        },
    }


def parse_tool_name(namespaced: str) -> tuple[str, str]:
    """Split a namespaced tool name into ``(server_name, tool_name)``."""
    server_name, _, tool_name = namespaced.partition(SEPARATOR)
    return server_name, tool_name
