from __future__ import annotations

import asyncio
import json
import logging
import re
import sys
import time
from pathlib import Path

from ollama_tool_use.config import load_config
from ollama_tool_use.llm_client import LLMClient
from ollama_tool_use.mcp_manager import MCPManager

log = logging.getLogger(__name__)

SYSTEM_PROMPT = (
    "You are a helpful assistant with access to tools. "
    "Use the available tools when needed to answer the user's questions."
)

MAX_TOOL_ITERATIONS = 50


def _build_extraction_prompt(target: str) -> str:
    """Build a system prompt that instructs the LLM to extract *target* from a PDF."""
    return (
        f"You are a document analysis assistant. Your task is to extract all "
        f"{target} from a PDF document.\n\n"
        "STEP 1: Call pdf_tools__pdf_to_images with the PDF path to convert pages to images.\n"
        "STEP 2: For each page image, call pdf_tools__ocr_extract_text to get text with bounding boxes.\n"
        "STEP 3: Optionally call pdf_tools__detect_layout for additional context.\n"
        f"STEP 4: Analyze the OCR results to identify all {target}. Use surrounding "
        "text as context (labels, headers, nearby words) to determine what each "
        "piece of text represents. Be aware that handwritten text may be misread "
        "by OCR — common misreads include: O or o -> 0, l or I or i -> 1, "
        "S or s -> 5, B or b -> 8, Z or z -> 2, g or q -> 9. "
        "Consider these corrections when a text fragment looks like it could be "
        f"a {target} based on context.\n\n"
        "IMPORTANT: When you have finished analyzing all pages, respond with ONLY "
        "a JSON object (no markdown, no explanation, no extra text). Use this exact schema:\n"
        "{\n"
        '  "items": [\n'
        "    {\n"
        '      "value": "<the extracted value>",\n'
        '      "page": <1-based page number>,\n'
        '      "bounding_box": [x_min, y_min, x_max, y_max],\n'
        '      "confidence": "high" | "medium" | "low",\n'
        '      "context": "<nearby text that helped identify this>"\n'
        "    }\n"
        "  ]\n"
        "}\n\n"
        "If no items are found, return {\"items\": []}.\n"
        "Do NOT include any text before or after the JSON object."
    )


def _extract_json(text: str) -> dict:
    """Parse a JSON object from the LLM's response text."""
    # Try direct parse first
    stripped = text.strip()
    try:
        return json.loads(stripped)
    except json.JSONDecodeError:
        pass

    # Try extracting from ```json ... ``` fenced blocks
    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", stripped, re.DOTALL)
    if m:
        try:
            return json.loads(m.group(1))
        except json.JSONDecodeError:
            pass

    # Try finding the outermost { ... }
    m = re.search(r"\{.*\}", stripped, re.DOTALL)
    if m:
        try:
            return json.loads(m.group(0))
        except json.JSONDecodeError:
            pass

    raise ValueError(f"Could not extract JSON from LLM response:\n{text}")


async def _run_tool_loop(
    llm: LLMClient,
    mcp: MCPManager,
    tools: list[dict],
    messages: list[dict],
    timings: list[dict] | None = None,
) -> str | None:
    """Run the LLM tool-calling loop until a final text response or max iterations.

    Returns the final assistant text, or None if max iterations were reached.
    If *timings* is provided, appends ``{"label": ..., "ms": ...}`` dicts for
    every LLM call and tool call.
    """
    for iteration in range(MAX_TOOL_ITERATIONS):
        t0 = time.perf_counter()
        response = await llm.chat(messages, tools=tools if tools else None)
        llm_ms = (time.perf_counter() - t0) * 1000
        choice = response.choices[0]
        msg = choice.message

        if msg.tool_calls:
            if timings is not None:
                timings.append({"label": "llm (tool selection)", "ms": llm_ms})
            print(f"  [LLM took {llm_ms:.0f} ms]", file=sys.stderr)
            messages.append(msg.model_dump(exclude_none=True))

            for tool_call in msg.tool_calls:
                fn_name = tool_call.function.name
                try:
                    fn_args = json.loads(tool_call.function.arguments)
                except json.JSONDecodeError:
                    fn_args = {}

                print(f"  [Calling tool: {fn_name}]", file=sys.stderr)
                log.debug("Tool call args: %s", fn_args)

                t0 = time.perf_counter()
                try:
                    result = await mcp.call_tool(fn_name, fn_args)
                except Exception as exc:
                    result = f"Error calling tool: {exc}"
                    log.exception("Tool call failed")
                tool_ms = (time.perf_counter() - t0) * 1000

                print(f"  [{fn_name} took {tool_ms:.0f} ms]", file=sys.stderr)
                if timings is not None:
                    timings.append({"label": fn_name, "ms": tool_ms})

                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tool_call.id,
                        "content": result,
                    }
                )
        else:
            if timings is not None:
                timings.append({"label": "llm (final analysis)", "ms": llm_ms})
            print(f"  [LLM final analysis took {llm_ms:.0f} ms]", file=sys.stderr)
            content = msg.content or ""
            messages.append({"role": "assistant", "content": content})
            return content

    print("  [Stopped: reached max tool-call iterations]", file=sys.stderr)
    return None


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
        reply = await _run_tool_loop(llm, mcp, tools, messages)
        if reply is not None:
            print(f"\n{reply}")


async def run_llm_extraction(
    llm: LLMClient,
    mcp: MCPManager,
    tools: list[dict],
    pdf_path: str,
    target: str,
) -> None:
    """Use the LLM to orchestrate tools and extract *target* from a PDF."""
    system_prompt = _build_extraction_prompt(target)
    messages: list[dict] = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": f"Extract all {target} from: {pdf_path}"},
    ]

    print(f"Extracting {target} from {pdf_path} ...", file=sys.stderr)
    timings: list[dict] = []
    reply = await _run_tool_loop(llm, mcp, tools, messages, timings=timings)

    if reply is None:
        print("Error: LLM did not produce a final response", file=sys.stderr)
        sys.exit(1)

    try:
        result = _extract_json(reply)
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)

    # Print timing summary
    print("\n--- Timing Summary ---", file=sys.stderr)
    total_ms = 0.0
    for t in timings:
        print(f"  {t['label']}: {t['ms']:.0f} ms", file=sys.stderr)
        total_ms += t["ms"]
    print(f"  {'total':}: {total_ms:.0f} ms", file=sys.stderr)

    print(json.dumps(result, indent=2))


async def main(
    pdf_path: str | None = None,
    target: str = "phone numbers",
) -> None:
    config = load_config()
    mcp = MCPManager()

    try:
        print("Connecting to MCP servers...", file=sys.stderr)
        await mcp.connect_all(config.mcp_servers)

        print("Discovering tools...", file=sys.stderr)
        tools = await mcp.discover_tools()
        tool_names = [t["function"]["name"] for t in tools]
        print(f"Found {len(tools)} tool(s): {tool_names}", file=sys.stderr)

        llm = LLMClient(config.ollama_base_url, config.model)

        if pdf_path:
            abs_path = str(Path(pdf_path).resolve())
            await run_llm_extraction(llm, mcp, tools, abs_path, target)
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

    target = "phone numbers"
    if "--target" in sys.argv:
        idx = sys.argv.index("--target")
        if idx + 1 < len(sys.argv):
            target = sys.argv[idx + 1]
        else:
            print("Error: --target requires a value", file=sys.stderr)
            sys.exit(1)

    asyncio.run(main(pdf_path=pdf_path, target=target))


if __name__ == "__main__":
    cli_entry()
