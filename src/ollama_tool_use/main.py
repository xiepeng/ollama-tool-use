from __future__ import annotations

import asyncio
import json
import logging
import sys

from ollama_tool_use.config import load_config
from ollama_tool_use.llm_client import LLMClient
from ollama_tool_use.mcp_manager import MCPManager

log = logging.getLogger(__name__)

SYSTEM_PROMPT = (
    "You are a helpful assistant with access to tools. "
    "Use the available tools when needed to answer the user's questions."
)

MAX_TOOL_ITERATIONS = 10


async def repl(llm: LLMClient, mcp: MCPManager, tools: list[dict]) -> None:
    messages: list[dict] = [{"role": "system", "content": SYSTEM_PROMPT}]

    while True:
        try:
            user_input = await asyncio.to_thread(input, "\nYou: ")
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye.")
            break

        if user_input.strip().lower() in ("exit", "quit"):
            print("Goodbye.")
            break

        messages.append({"role": "user", "content": user_input})

        # Tool-calling loop
        for iteration in range(MAX_TOOL_ITERATIONS):
            response = await llm.chat(messages, tools=tools if tools else None)
            choice = response.choices[0]
            msg = choice.message

            if msg.tool_calls:
                # Append the assistant message (with tool_calls) to history
                messages.append(msg.model_dump(exclude_none=True))

                for tool_call in msg.tool_calls:
                    fn_name = tool_call.function.name
                    try:
                        fn_args = json.loads(tool_call.function.arguments)
                    except json.JSONDecodeError:
                        fn_args = {}

                    print(f"  [Calling tool: {fn_name}]")
                    log.debug("Tool call args: %s", fn_args)

                    try:
                        result = await mcp.call_tool(fn_name, fn_args)
                    except Exception as exc:
                        result = f"Error calling tool: {exc}"
                        log.exception("Tool call failed")

                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tool_call.id,
                            "content": result,
                        }
                    )
            else:
                # Final text response
                print(f"\nAssistant: {msg.content}")
                messages.append({"role": "assistant", "content": msg.content or ""})
                break
        else:
            print("\n  [Stopped: reached max tool-call iterations]")


async def main() -> None:
    config = load_config()
    mcp = MCPManager()

    try:
        print("Connecting to MCP servers...")
        await mcp.connect_all(config.mcp_servers)

        print("Discovering tools...")
        tools = await mcp.discover_tools()
        tool_names = [t["function"]["name"] for t in tools]
        print(f"Found {len(tools)} tool(s): {tool_names}")

        llm = LLMClient(config.ollama_base_url, config.model)

        print("\nReady. Type your message (or 'exit' to quit).")
        await repl(llm, mcp, tools)
    finally:
        await mcp.cleanup()


def cli_entry() -> None:
    logging.basicConfig(
        level=logging.WARNING,
        format="%(levelname)s %(name)s: %(message)s",
    )
    if "--debug" in sys.argv:
        logging.getLogger("ollama_tool_use").setLevel(logging.DEBUG)

    asyncio.run(main())


if __name__ == "__main__":
    cli_entry()
