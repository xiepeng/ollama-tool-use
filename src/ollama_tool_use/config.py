from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class ServerConfig:
    command: str
    args: list[str] = field(default_factory=list)
    env: dict[str, str] = field(default_factory=dict)


@dataclass
class Config:
    mcp_servers: dict[str, ServerConfig]
    model: str = "GPT-OSS:120b"
    ollama_base_url: str = "http://localhost:11434/v1"


def load_config(path: str = "mcp_servers.json") -> Config:
    config_path = Path(path)
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path.resolve()}")

    with open(config_path) as f:
        raw = json.load(f)

    servers: dict[str, ServerConfig] = {}
    for name, srv in raw.get("mcpServers", {}).items():
        servers[name] = ServerConfig(
            command=srv["command"],
            args=srv.get("args", []),
            env=srv.get("env", {}),
        )

    return Config(
        mcp_servers=servers,
        model=raw.get("model", "GPT-OSS:120b"),
        ollama_base_url=raw.get("ollamaBaseUrl", "http://localhost:11434/v1"),
    )
