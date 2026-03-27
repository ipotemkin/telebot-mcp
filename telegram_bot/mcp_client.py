"""HTTP MCP client (Streamable HTTP) for calling product-mcp tools.

Аргументы инструментов (limit, offset, sorting, query)
передаются в MCP как есть из ответа модели.
Схемы: telegram_bot/bot.py, mcp_server/server.py.
"""

from __future__ import annotations

import json
import logging
from typing import Any

import mcp.types as mcp_types
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client

from api_logging import elapsed_ms, log_block, now_perf

logger = logging.getLogger("telegram_bot.mcp")


def _content_text_parts(result: mcp_types.CallToolResult) -> list[str]:
    """Extract text payloads from tool result content blocks."""
    parts: list[str] = []
    for block in result.content:
        text_attr: Any = getattr(block, "text", None)
        if text_attr is not None:
            parts.append(str(text_attr))
    return parts


def _format_tool_result(result: mcp_types.CallToolResult) -> str:
    """Serialize MCP tool result to text for the LLM."""
    parts: list[str] = _content_text_parts(result)
    if result.isError:
        detail: str = " ".join(parts).strip() if parts else "tool_error"
        return json.dumps({"error": detail}, ensure_ascii=False)
    if parts:
        return "\n".join(parts)
    if result.structuredContent is not None:
        return json.dumps(
            result.structuredContent,
            ensure_ascii=False,
        )
    return "{}"


def _result_for_log(result: mcp_types.CallToolResult) -> dict[str, Any]:
    """Full tool result for logs (serializable)."""
    blocks: list[Any] = []
    for block in result.content:
        dump_fn: Any = getattr(block, "model_dump", None)
        if callable(dump_fn):
            blocks.append(dump_fn())
        else:
            blocks.append({"text": getattr(block, "text", None)})
    return {
        "isError": result.isError,
        "content": blocks,
        "structuredContent": result.structuredContent,
    }


async def call_mcp_tools(
    mcp_base_url: str,
    invocations: list[tuple[str, str, dict[str, Any]]],
    *,
    chat_id: int | None = None,
) -> list[tuple[str, str]]:
    """
    Call several MCP tools in one session.

    invocations: (tool_call_id, tool_name, arguments dict)
    Returns: (tool_call_id, result text)
    """
    if not invocations:
        return []

    ctx: str = f"chat_id={chat_id}" if chat_id is not None else "chat_id=—"
    batch_t0: float = now_perf()
    req_payload: list[dict[str, Any]] = [
        {
            "tool_call_id": tc_id,
            "tool_name": name,
            "arguments": args,
        }
        for tc_id, name, args in invocations
    ]
    log_block(
        logger,
        f"MCP batch request [{ctx}] url={mcp_base_url}",
        req_payload,
    )

    async with streamable_http_client(mcp_base_url) as (
        read_stream,
        write_stream,
        _get_sid,
    ):
        async with ClientSession(read_stream, write_stream) as session:
            init_t0: float = now_perf()
            await session.initialize()
            init_ms: float = elapsed_ms(init_t0)
            logger.info(
                "MCP session.initialize done [%s] in %.2f ms",
                ctx,
                init_ms,
            )
            out: list[tuple[str, str]] = []
            for tc_id, name, args in invocations:
                call_t0: float = now_perf()
                raw: mcp_types.CallToolResult = await session.call_tool(
                    name,
                    args,
                )
                call_ms: float = elapsed_ms(call_t0)
                text_out: str = _format_tool_result(raw)
                log_block(
                    logger,
                    (
                        f"MCP tools/call response [{ctx}] "
                        f"tool={name} id={tc_id} "
                        f"time_ms={call_ms:.2f}"
                    ),
                    {
                        "request": {"name": name, "arguments": args},
                        "response_full": _result_for_log(raw),
                        "text_passed_to_llm": text_out,
                    },
                )
                out.append((tc_id, text_out))

    total_ms: float = elapsed_ms(batch_t0)
    logger.info(
        "MCP batch finished [%s] invocations=%s total_time_ms=%.2f",
        ctx,
        len(invocations),
        total_ms,
    )
    return out
