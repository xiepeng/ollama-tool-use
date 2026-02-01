from __future__ import annotations

from openai import AsyncOpenAI


class LLMClient:
    """Thin wrapper around AsyncOpenAI pointed at Ollama's /v1 endpoint."""

    def __init__(self, base_url: str, model: str) -> None:
        self._client = AsyncOpenAI(
            base_url=base_url,
            api_key="ollama",  # Ollama ignores API keys; SDK requires a non-empty value
        )
        self._model = model

    async def chat(
        self,
        messages: list[dict],
        tools: list[dict] | None = None,
    ):
        """Send a chat-completion request and return the raw response."""
        kwargs: dict = {
            "model": self._model,
            "messages": messages,
        }
        if tools:
            kwargs["tools"] = tools
        return await self._client.chat.completions.create(**kwargs)
