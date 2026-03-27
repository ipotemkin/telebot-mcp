"""Environment and runtime settings (Pydantic)."""

from __future__ import annotations

from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

_ROOT: Path = Path(__file__).resolve().parent.parent


class BotSettings(BaseSettings):
    """Telegram, ProxyAPI (OpenAI-compatible), and MCP HTTP endpoint."""

    model_config = SettingsConfigDict(
        env_file=_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    TELEGRAM_BOT_TOKEN: str = Field(
        ...,
        description="Токен бота от @BotFather",
    )
    PROXYAPI_API_KEY: str = Field(
        ...,
        description="Ключ ProxyAPI для Chat Completions",
    )
    OPENAI_BASE_URL: str = Field(
        default="https://api.proxyapi.ru/openai/v1",
        description="Базовый URL OpenAI-совместимого API",
    )
    OPENAI_MODEL: str = Field(
        default="gpt-4o-mini",
        description="Имя модели для чата",
    )
    MCP_BASE_URL: str = Field(
        default="http://127.0.0.1:8765/mcp",
        description=(
            "Streamable HTTP MCP (/mcp). Порт = MCP_PORT в .env."
        ),
    )
    BOT_CONTEXT_DB_PATH: Path = Field(
        default=_ROOT / "data" / "bot_context.db",
        description="SQLite для истории чатов бота",
    )


def load_settings() -> BotSettings:
    """Load settings from .env and environment."""
    return BotSettings()
