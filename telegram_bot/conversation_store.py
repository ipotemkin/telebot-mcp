"""Chat history: last N messages in memory + SQLite backup."""

from __future__ import annotations

import asyncio
import json
import sqlite3
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from openai.types.chat import ChatCompletionMessageParam

MAX_STORED_MESSAGES: int = 10


def _strip_prefix_tools(
    messages: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], bool]:
    """Remove tool messages not preceded by assistant tool_calls in-window."""
    removed: bool = False
    out: list[dict[str, Any]] = list(messages)
    while out and out[0].get("role") == "tool":
        out.pop(0)
        removed = True
    return out, removed


def _strip_suffix_tools(
    messages: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], bool]:
    """Remove trailing tool rows (incomplete round or bad slice)."""
    removed: bool = False
    out: list[dict[str, Any]] = list(messages)
    while out and out[-1].get("role") == "tool":
        out.pop()
        removed = True
    return out, removed


def _strip_suffix_assistant_tool_calls(
    messages: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], bool]:
    """Drop assistant rows that still wait for tool results."""
    removed: bool = False
    out: list[dict[str, Any]] = list(messages)
    while out and out[-1].get("role") == "assistant":
        last: dict[str, Any] = out[-1]
        if not last.get("tool_calls"):
            break
        out.pop()
        removed = True
    return out, removed


def _strip_assistant_tc_without_following_tool(
    messages: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], bool]:
    """Remove assistant+tool_calls not immediately followed by a tool row."""
    removed: bool = False
    out: list[dict[str, Any]] = list(messages)
    idx: int = 0
    while idx < len(out):
        row: dict[str, Any] = out[idx]
        is_tc_assistant: bool = (
            row.get("role") == "assistant" and bool(row.get("tool_calls"))
        )
        if not is_tc_assistant:
            idx += 1
            continue
        has_tool_next: bool = (
            idx + 1 < len(out) and out[idx + 1].get("role") == "tool"
        )
        if has_tool_next:
            idx += 1
            continue
        out.pop(idx)
        removed = True
    return out, removed


def sanitize_messages(
    messages: list[ChatCompletionMessageParam],
) -> list[ChatCompletionMessageParam]:
    """
    Fix history after naive trims or partial saves.

    OpenAI requires each tool message to follow an assistant message with
    matching tool_calls. Leading/trailing tool rows and a trailing
    assistant-with-tool_calls without tool lines are removed iteratively.
    """
    m: list[dict[str, Any]] = [dict(x) for x in messages]
    changed: bool = True
    while changed:
        changed = False
        m, c = _strip_prefix_tools(m)
        changed = changed or c
        m, c = _strip_suffix_tools(m)
        changed = changed or c
        m, c = _strip_suffix_assistant_tool_calls(m)
        changed = changed or c
        m, c = _strip_assistant_tc_without_following_tool(m)
        changed = changed or c
    return m


def trim_messages(
    messages: list[ChatCompletionMessageParam],
) -> list[ChatCompletionMessageParam]:
    """Keep last N messages; drop fragments that break tool-call chains."""
    cleaned: list[ChatCompletionMessageParam] = sanitize_messages(
        list(messages),
    )
    if len(cleaned) <= MAX_STORED_MESSAGES:
        return cleaned
    tail: list[ChatCompletionMessageParam] = sanitize_messages(
        cleaned[-MAX_STORED_MESSAGES:],
    )
    return tail


class ConversationStore:
    """In-memory sessions with SQLite persistence."""

    def __init__(self, db_path: Path) -> None:
        self._path: Path = db_path
        self._memory: dict[int, list[dict[str, Any]]] = {}
        self._chat_locks: dict[int, asyncio.Lock] = {}

    def load_from_disk(self) -> None:
        """Create table, load rows into memory."""
        self._path.parent.mkdir(parents=True, exist_ok=True)
        conn: sqlite3.Connection = sqlite3.connect(self._path)
        try:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS chat_sessions (
                    chat_id INTEGER PRIMARY KEY NOT NULL,
                    messages_json TEXT NOT NULL
                )
                """
            )
            cur: sqlite3.Cursor = conn.execute(
                "SELECT chat_id, messages_json FROM chat_sessions"
            )
            for row in cur.fetchall():
                cid: int = int(row[0])
                blob: str = str(row[1])
                try:
                    data: Any = json.loads(blob)
                except json.JSONDecodeError:
                    continue
                if isinstance(data, list):
                    raw_list: list[dict[str, Any]] = list(data)
                    self._memory[cid] = [
                        dict(x) for x in sanitize_messages(raw_list)
                    ]
            conn.commit()
        finally:
            conn.close()

    def session_count(self) -> int:
        """Number of chats loaded in memory."""
        return len(self._memory)

    def get(self, chat_id: int) -> list[ChatCompletionMessageParam]:
        """History without system message (copy), API-safe."""
        raw: list[dict[str, Any]] = self._memory.get(chat_id, [])
        copied: list[dict[str, Any]] = [dict(m) for m in raw]
        return sanitize_messages(copied)

    def set(
        self,
        chat_id: int,
        messages: list[ChatCompletionMessageParam],
    ) -> None:
        """Trim, update RAM, upsert SQLite."""
        trimmed: list[ChatCompletionMessageParam] = trim_messages(
            list(messages),
        )
        as_dicts: list[dict[str, Any]] = [
            dict(m) for m in trimmed
        ]
        self._memory[chat_id] = as_dicts
        conn: sqlite3.Connection = sqlite3.connect(self._path)
        try:
            conn.execute(
                """
                INSERT OR REPLACE INTO chat_sessions
                    (chat_id, messages_json)
                VALUES (?, ?)
                """,
                (chat_id, json.dumps(as_dicts, ensure_ascii=False)),
            )
            conn.commit()
        finally:
            conn.close()

    def clear_chat(self, chat_id: int) -> None:
        """Remove chat history from RAM and SQLite."""
        self._memory.pop(chat_id, None)
        conn: sqlite3.Connection = sqlite3.connect(self._path)
        try:
            conn.execute(
                "DELETE FROM chat_sessions WHERE chat_id = ?",
                (chat_id,),
            )
            conn.commit()
        finally:
            conn.close()

    def _lock_for(self, chat_id: int) -> asyncio.Lock:
        if chat_id not in self._chat_locks:
            self._chat_locks[chat_id] = asyncio.Lock()
        return self._chat_locks[chat_id]

    @asynccontextmanager
    async def lock_chat(self, chat_id: int) -> AsyncIterator[None]:
        """Serialize handling per Telegram chat."""
        lock: asyncio.Lock = self._lock_for(chat_id)
        async with lock:
            yield
