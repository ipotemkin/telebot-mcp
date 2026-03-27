"""Telegram bot: natural language + OpenAI tools + MCP product-mcp."""

from __future__ import annotations

import asyncio
import json
import logging
from types import SimpleNamespace
from typing import Any

from aiogram import Bot, Dispatcher, F
from aiogram.client.default import DefaultBotProperties
from aiogram.filters import Command
from aiogram.types import Message
from openai import AsyncOpenAI
from openai.types.chat import (
    ChatCompletion,
    ChatCompletionAssistantMessageParam,
    ChatCompletionMessageParam,
    ChatCompletionToolMessageParam,
    ChatCompletionToolParam,
)

from api_logging import elapsed_ms, log_block, now_perf
from config import BotSettings, load_settings
from conversation_store import ConversationStore, trim_messages
from mcp_client import call_mcp_tools

logger = logging.getLogger(__name__)
llm_logger = logging.getLogger("telegram_bot.llm")

_MAX_TOOL_ROUNDS: int = 6

SYSTEM_PROMPT: str = (
    "Ты — вежливый помощник магазина. Отвечай по-русски, "
    "структурировано, с короткими списками и заголовками, "
    "без лишней воды.\n"
    "Контекст чата: в каждом запросе тебе передаётся история этого "
    "чата — до 10 последних сообщений (роли user, assistant, tool) "
    "плюс текущее сообщение пользователя. Это и есть «память» бота. "
    "Если спрашивают, сколько сообщений в памяти — смотри блок "
    "«Данные приложения» в конце системного сообщения; не придумывай "
    "число и не опирайся на количество пузырей в Telegram.\n"
    "Доступны инструменты каталога: список товаров, список категорий, "
    "поиск по имени, добавление товара, калькулятор выражений.\n"
    "Если запрос пользователя неясен, задай один уточняющий вопрос.\n"
    "Если для ответа нужны данные каталога или расчёт — обязательно "
    "вызови соответствующий инструмент.\n"
    "Когда передаёшь строки из "
    "ответа инструмента пользователю, "
    "копируй их **точно**; "
    "не подменяй кириллицу латиницей "
    "(С≠C, е≠e)."
)


def _system_prompt_for_request(stored_count: int) -> str:
    """Append store-backed stats so meta-answers about memory stay exact."""
    head: str = (
        "\n\nДанные приложения "
        "(строго, не выдумывать): в "
        "сохранённой истории этого "
        "чата сейчас "
    )
    mid: str = (
        " сообщений (user/assistant/tool). "
        "Системный промпт и текущее "
        "входящее сообщение "
        "пользователя в эту цифру "
        "не входят. Лимит сохранения: 10. "
        "Отвечая «сколько в памяти», "
        "используй только "
        "это число и лимит; "
        "при желании добавь, что "
        "плюс ещё есть текущая реплика."
    )
    tail: str = head + str(stored_count) + mid
    return SYSTEM_PROMPT + tail


_EMPTY_REPLY: str = "Не удалось сформировать ответ."

_OPENAI_TOOLS: list[ChatCompletionToolParam] = [
    {
        "type": "function",
        "function": {
            "name": "list_products",
            "description": (
                "Список товаров с пагинацией, сортировкой и фильтром "
                "по категории"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "limit": {
                        "type": "integer",
                        "description": (
                            "Сколько товаров вернуть (по умолчанию 10, "
                            "не более 500)"
                        ),
                    },
                    "offset": {
                        "type": "integer",
                        "description": (
                            "Сколько товаров пропустить с начала "
                            "(по умолчанию 0)"
                        ),
                    },
                    "sorting": {
                        "type": "string",
                        "description": (
                            "Поле: id, name, category, price. "
                            "Префикс - для убывания, напр. -price"
                        ),
                    },
                    "query": {
                        "type": "object",
                        "description": (
                            "Фильтр: только ключ category — точное имя "
                            "категории"
                        ),
                        "properties": {
                            "category": {
                                "type": "string",
                                "description": "Имя категории",
                            },
                        },
                        "additionalProperties": False,
                    },
                },
                "required": [],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_categories",
            "description": (
                "Список уникальных категорий товаров в алфавитном порядке"
            ),
            "parameters": {
                "type": "object",
                "properties": {},
                "required": [],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "find_product",
            "description": (
                "Найти товары по подстроке в названии "
                "без учёта регистра (включая кириллицу)"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {
                        "type": "string",
                        "description": "Фрагмент названия для поиска",
                    },
                },
                "required": ["name"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "add_product",
            "description": "Добавить новый товар в каталог",
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "category": {"type": "string"},
                    "price": {"type": "number"},
                },
                "required": ["name", "category", "price"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calculate",
            "description": (
                "Безопасно вычислить арифметическое выражение "
                "(+, -, *, /, скобки)"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": "Выражение, например (2+3)*4",
                    },
                },
                "required": ["expression"],
                "additionalProperties": False,
            },
        },
    },
]


def _assistant_payload(
    msg: Any,
) -> ChatCompletionAssistantMessageParam:
    """Build assistant message dict including tool_calls."""
    payload: ChatCompletionAssistantMessageParam = {
        "role": "assistant",
        "content": msg.content,
    }
    if msg.tool_calls:
        payload["tool_calls"] = [
            {
                "id": tc.id,
                "type": "function",
                "function": {
                    "name": tc.function.name,
                    "arguments": tc.function.arguments,
                },
            }
            for tc in msg.tool_calls
        ]
    return payload


def _history_after_turn(
    messages: list[ChatCompletionMessageParam],
) -> list[ChatCompletionMessageParam]:
    """Drop system, keep last 10."""
    without_system: list[ChatCompletionMessageParam] = list(messages[1:])
    return trim_messages(without_system)


def _decode_json_string_list(raw: str) -> list[str] | None:
    """Parse JSON array of strings; None if invalid."""
    try:
        data: Any = json.loads(raw)
    except json.JSONDecodeError:
        return None
    if not isinstance(data, list):
        return None
    out: list[str] = []
    for item in data:
        if not isinstance(item, str):
            return None
        out.append(item)
    return out


def _categories_reply_from_tools(
    tool_calls: list[Any],
    tool_texts: list[tuple[str, str]],
) -> str | None:
    """
    If the only tool was list_categories with a JSON list, build the user
    reply here so the LLM cannot corrupt Cyrillic when retyping names.
    """
    if len(tool_calls) != 1 or len(tool_texts) != 1:
        return None
    tc0: Any = tool_calls[0]
    tid: str
    text: str
    tid, text = tool_texts[0]
    if tc0.id != tid:
        return None
    if tc0.function.name != "list_categories":
        return None
    categories: list[str] | None = _decode_json_string_list(text.strip())
    if not categories:
        return None
    title: str = "Вот список категорий товаров:"
    lines: list[str] = [title, ""]
    for idx, cat in enumerate(categories, start=1):
        lines.append(f"{idx}. {cat}")
    lines.append("")
    tail: str = "Нужны детали — напишите."
    lines.append(tail)
    return "\n".join(lines)


async def _chat_completion_logged(
    client: AsyncOpenAI,
    *,
    chat_id: int,
    model: str,
    messages: list[ChatCompletionMessageParam],
    tools: list[ChatCompletionToolParam],
) -> ChatCompletion:
    """chat.completions.create with full request/response and token logs."""
    t0: float = now_perf()
    log_block(
        llm_logger,
        f"LLM chat.completions request chat_id={chat_id}",
        {"model": model, "messages": messages, "tools": tools},
    )
    response: ChatCompletion = await client.chat.completions.create(
        model=model,
        messages=messages,
        tools=tools,
    )
    ms: float = elapsed_ms(t0)
    usage_dump: dict[str, Any] | None = None
    if response.usage is not None:
        usage_dump = response.usage.model_dump()
        llm_logger.info(
            "LLM tokens chat_id=%s prompt=%s completion=%s total=%s "
            "time_ms=%.2f",
            chat_id,
            response.usage.prompt_tokens,
            response.usage.completion_tokens,
            response.usage.total_tokens,
            ms,
        )
    else:
        llm_logger.info(
            "LLM tokens chat_id=%s usage=None time_ms=%.2f",
            chat_id,
            ms,
        )
    resp_title = (
        f"LLM chat.completions response chat_id={chat_id} "
        f"time_ms={ms:.2f}"
    )
    log_block(
        llm_logger,
        resp_title,
        {
            "usage": usage_dump,
            "response_full": response.model_dump(),
        },
    )
    return response


async def _reply_with_tools(
    settings: BotSettings,
    client: AsyncOpenAI,
    prior_history: list[ChatCompletionMessageParam],
    user_text: str,
    chat_id: int,
) -> tuple[str, list[ChatCompletionMessageParam] | None]:
    """Chat loop with OpenAI tools backed by MCP."""
    turn_t0: float = now_perf()
    stored_n: int = len(prior_history)
    messages: list[ChatCompletionMessageParam] = [
        {"role": "system", "content": _system_prompt_for_request(stored_n)},
        *prior_history,
        {"role": "user", "content": user_text},
    ]
    try:
        for _ in range(_MAX_TOOL_ROUNDS):
            response = await _chat_completion_logged(
                client,
                chat_id=chat_id,
                model=settings.OPENAI_MODEL,
                messages=messages,
                tools=_OPENAI_TOOLS,
            )
            choice = response.choices[0]
            msg = choice.message
            if not msg.tool_calls:
                text: str = msg.content or _EMPTY_REPLY
                messages.append(_assistant_payload(msg))
                hist: list[ChatCompletionMessageParam] = _history_after_turn(
                    messages,
                )
                return text, hist

            messages.append(_assistant_payload(msg))
            invocations: list[tuple[str, str, dict[str, Any]]] = []
            for tc in msg.tool_calls:
                args_raw: str = tc.function.arguments or "{}"
                try:
                    parsed: dict[str, Any] = json.loads(args_raw)
                except json.JSONDecodeError:
                    parsed = {}
                invocations.append((tc.id, tc.function.name, parsed))

            tool_texts: list[tuple[str, str]] = await call_mcp_tools(
                settings.MCP_BASE_URL,
                invocations,
                chat_id=chat_id,
            )
            by_id: dict[str, str] = {tid: txt for tid, txt in tool_texts}
            for tc in msg.tool_calls:
                content: str = by_id.get(tc.id, '{"error":"no_result"}')
                tool_msg: ChatCompletionToolMessageParam = {
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": content,
                }
                messages.append(tool_msg)

            direct: str | None = _categories_reply_from_tools(
                list(msg.tool_calls),
                tool_texts,
            )
            if direct is not None:
                final_assistant: Any = SimpleNamespace(
                    content=direct,
                    tool_calls=None,
                )
                messages.append(_assistant_payload(final_assistant))
                hist_done: list[ChatCompletionMessageParam] = (
                    _history_after_turn(messages)
                )
                return direct, hist_done

        err: str = (
            "Слишком много шагов с инструментами. "
            "Попробуйте упростить запрос."
        )
        return err, None
    finally:
        logger.info(
            "LLM+MCP turn finished chat_id=%s wall_time_ms=%.2f",
            chat_id,
            elapsed_ms(turn_t0),
        )


async def _on_text(
    message: Message,
    settings: BotSettings,
    store: ConversationStore,
) -> None:
    if not message.text:
        return
    chat_id: int = int(message.chat.id)
    client = AsyncOpenAI(
        api_key=settings.PROXYAPI_API_KEY,
        base_url=settings.OPENAI_BASE_URL,
    )
    async with store.lock_chat(chat_id):
        prior: list[ChatCompletionMessageParam] = store.get(chat_id)
        try:
            answer: str
            new_hist: list[ChatCompletionMessageParam] | None
            answer, new_hist = await _reply_with_tools(
                settings,
                client,
                prior,
                message.text,
                chat_id,
            )
        except Exception:
            logger.exception("LLM or MCP failure")
            await message.answer(
                "Произошла ошибка при обработке. "
                "Проверьте MCP-сервер и ключи API.",
            )
            return
        if new_hist is not None:
            store.set(chat_id, new_hist)
    await message.answer(answer)


def _build_dispatcher(
    settings: BotSettings,
    store: ConversationStore,
) -> Dispatcher:
    dp = Dispatcher()

    @dp.message(Command("clear"))
    async def _on_clear(msg: Message) -> None:
        chat_id: int = int(msg.chat.id)
        async with store.lock_chat(chat_id):
            store.clear_chat(chat_id)
        await msg.answer("История диалога очищена. Можете начать сначала.")

    @dp.message(F.text)
    async def _route(msg: Message) -> None:
        await _on_text(msg, settings, store)

    return dp


async def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    logging.getLogger("telegram_bot.llm").setLevel(logging.INFO)
    logging.getLogger("telegram_bot.mcp").setLevel(logging.INFO)
    settings: BotSettings = load_settings()
    store = ConversationStore(settings.BOT_CONTEXT_DB_PATH)
    store.load_from_disk()
    logger.info(
        "Loaded %s chat session(s) from SQLite",
        store.session_count(),
    )
    bot = Bot(
        settings.TELEGRAM_BOT_TOKEN,
        default=DefaultBotProperties(),
    )
    dp = _build_dispatcher(settings, store)
    await dp.start_polling(bot)


if __name__ == "__main__":
    asyncio.run(main())
