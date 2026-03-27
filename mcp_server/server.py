"""product-mcp: Streamable HTTP MCP server for the product catalog."""

from __future__ import annotations

import json
import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from mcp.server.fastmcp import FastMCP
from pydantic_settings import BaseSettings, SettingsConfigDict

from db import init_database
from tools import add_product_row
from tools import calculate_expression
from tools import find_products_by_name
from tools import list_product_categories
from tools import list_products as fetch_products


_ROOT = Path(__file__).resolve().parent.parent
_ENV_FILE = _ROOT / ".env"


class McpServerSettings(BaseSettings):
    """Host and port from environment."""

    model_config = SettingsConfigDict(
        env_file=os.environ.get(
            "PRODUCT_MCP_ENV_FILE",
            str(_ENV_FILE),
        ),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    MCP_HOST: str = "127.0.0.1"
    MCP_PORT: int = 8765


@asynccontextmanager
async def _lifespan(_app: FastMCP[Any]) -> AsyncIterator[dict[str, Any]]:
    init_database()
    yield {}


_settings = McpServerSettings()
mcp = FastMCP(
    "product-mcp",
    json_response=True,
    host=_settings.MCP_HOST,
    port=_settings.MCP_PORT,
    lifespan=_lifespan,
)


@mcp.tool()
def list_products(
    limit: int = 10,
    offset: int = 0,
    sorting: str | None = None,
    query: dict[str, Any] | None = None,
) -> str:
    """
    Список товаров: limit/offset, сортировка (name, -price, …),
    query.category — фильтр по категории.
    """
    try:
        data: list[dict[str, Any]] = fetch_products(
            limit=limit,
            offset=offset,
            sorting=sorting,
            query=query,
        )
        return json.dumps(data, ensure_ascii=False)
    except ValueError as exc:
        return json.dumps({"error": str(exc)}, ensure_ascii=False)


@mcp.tool()
def list_categories() -> str:
    """Возвращает список уникальных категорий товаров по алфавиту."""
    cats: list[str] = list_product_categories()
    return json.dumps(cats, ensure_ascii=False)


@mcp.tool()
def find_product(name: str) -> str:
    """Ищет товары по подстроке в названии (без учёта регистра)."""
    found: list[dict[str, Any]] = find_products_by_name(name)
    return json.dumps(found, ensure_ascii=False)


@mcp.tool()
def add_product(name: str, category: str, price: float) -> str:
    """Добавляет новый товар: имя, категория, цена."""
    try:
        row: dict[str, Any] = add_product_row(name, category, price)
        return json.dumps(row, ensure_ascii=False)
    except ValueError as exc:
        return json.dumps({"error": str(exc)}, ensure_ascii=False)


@mcp.tool()
def calculate(expression: str) -> str:
    """Безопасный калькулятор: +, -, *, /, скобки. Без eval."""
    try:
        value: float = calculate_expression(expression)
        return json.dumps({"result": value}, ensure_ascii=False)
    except (ValueError, SyntaxError) as exc:
        return json.dumps({"error": str(exc)}, ensure_ascii=False)


if __name__ == "__main__":
    mcp.run(transport="streamable-http")
