"""Example MCP server that provides a web_fetch tool.

Run standalone:  python examples/fetch_server.py
Typically launched automatically via mcp_servers.json config.
"""
from __future__ import annotations

import httpx
from mcp.server.fastmcp import FastMCP

mcp = FastMCP("fetch")

MAX_RESPONSE_CHARS = 10_000


@mcp.tool()
async def web_fetch(url: str) -> str:
    """Fetch the content of a web page and return its text.

    Args:
        url: The URL to fetch.
    """
    async with httpx.AsyncClient(follow_redirects=True, timeout=30) as client:
        response = await client.get(url)
        response.raise_for_status()
        text = response.text
        if len(text) > MAX_RESPONSE_CHARS:
            text = text[:MAX_RESPONSE_CHARS] + "\n\n[... truncated]"
        return text


if __name__ == "__main__":
    mcp.run(transport="stdio")
