from __future__ import annotations

import asyncio
import json
import logging
import sys
from pathlib import Path

from ollama_tool_use.config import load_config
from ollama_tool_use.llm_client import LLMClient
from ollama_tool_use.mcp_manager import MCPManager

log = logging.getLogger(__name__)

SYSTEM_PROMPT = (
    "You are a helpful assistant with access to tools. "
    "Use the available tools when needed to answer the user's questions."
)

PDF_SYSTEM_PROMPT = (
    "You are a document analysis assistant. You have tools to extract phone numbers "
    "from PDF files. When given a PDF path, use the tools in this order:\n"
    "1. Call pdf_to_images to convert the PDF pages to images\n"
    "2. For each page image, call ocr_extract_text to get text with bounding boxes\n"
    "3. For each page, call detect_layout with the image and OCR results\n"
    "4. For each page, call find_phone_numbers with the OCR results and page number\n"
    "5. Compile and report all found phone numbers with their bounding boxes and page numbers.\n"
    "Alternatively, you can use extract_phones_from_pdf for a single-call approach."
)

MAX_TOOL_ITERATIONS = 50


async def _run_tool_loop(
    llm: LLMClient,
    mcp: MCPManager,
    tools: list[dict],
    messages: list[dict],
) -> None:
    """Run the LLM tool-calling loop until a final text response or max iterations."""
    for iteration in range(MAX_TOOL_ITERATIONS):
        response = await llm.chat(messages, tools=tools if tools else None)
        choice = response.choices[0]
        msg = choice.message

        if msg.tool_calls:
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
            print(f"\n{msg.content}")
            messages.append({"role": "assistant", "content": msg.content or ""})
            return
    else:
        print("\n  [Stopped: reached max tool-call iterations]")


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
        await _run_tool_loop(llm, mcp, tools, messages)


async def run_pdf_extraction(
    llm: LLMClient, mcp: MCPManager, tools: list[dict], pdf_path: str,
) -> None:
    """Process a PDF for phone number extraction and exit."""
    messages: list[dict] = [
        {"role": "system", "content": PDF_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                f"Extract all phone numbers from the PDF file at: {pdf_path}\n"
                "Use the available tools to process each page. Report every phone "
                "number found along with its bounding box coordinates and page number."
            ),
        },
    ]
    await _run_tool_loop(llm, mcp, tools, messages)


async def main(pdf_path: str | None = None) -> None:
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

        if pdf_path:
            abs_path = str(Path(pdf_path).resolve())
            print(f"\nProcessing PDF: {abs_path}")
            await run_pdf_extraction(llm, mcp, tools, abs_path)
        else:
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

    pdf_path = None
    if "--pdf" in sys.argv:
        idx = sys.argv.index("--pdf")
        if idx + 1 < len(sys.argv):
            pdf_path = sys.argv[idx + 1]
        else:
            print("Error: --pdf requires a file path argument", file=sys.stderr)
            sys.exit(1)

    asyncio.run(main(pdf_path=pdf_path))


if __name__ == "__main__":
    cli_entry()
