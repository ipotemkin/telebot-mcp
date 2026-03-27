# product-mcp + Telegram

Два компонента: **MCP-сервер** `product-mcp` (SQLite, инструменты каталога и
безопасный калькулятор) и **Telegram-бот** на aiogram 3, который вызывает MCP
по HTTP и модель OpenAI через ProxyAPI.

## Требования

- Python 3.11+
- Ключ [ProxyAPI](https://proxyapi.ru/) и токен бота от [@BotFather](https://t.me/BotFather)

## Установка

Создайте виртуальное окружение в корне проекта (рекомендуется):

```bash
python3 -m venv venv
source venv/bin/activate
```

### MCP-сервер

```bash
pip install -r mcp_server/requirements.txt
```

### Telegram-бот

```bash
pip install -r telegram_bot/requirements.txt
```

Скопируйте `/.env.example` в `/.env` и заполните переменные.

## Запуск

1. **MCP-сервер** (отдельный терминал):

   ```bash
   cd mcp_server
   python server.py
   ```

   По умолчанию слушает `http://127.0.0.1:8765/mcp`. Порт и хост задаются
   через `MCP_HOST` и `MCP_PORT` в `.env` в корне проекта.

   При первом запуске создаётся `data/products.db` и заполняется 100 тестовыми
   товарами.

   После обновления кода MCP-сервер нужно **перезапустить**. Иначе бот будет
   получать ответ `Unknown tool: …` для новых инструментов, пока работает старый
   процесс на том же порту.

   Важно: порт в `MCP_BASE_URL` у бота **должен совпадать** с `MCP_PORT`, на
   котором вы реально запустили `server.py`. Если сервер на `8766`, а в `.env`
   оставить `http://127.0.0.1:8765/mcp`, бот будет ходить на другой процесс
   (или к устаревшему экземпляру на `8765`).

2. **Бот** (второй терминал, из корня репозитория):

   ```bash
   cd telegram_bot
   python bot.py
   ```

Убедитесь, что `MCP_BASE_URL` в `.env` указывает на **тот же** хост и порт,
что и у запущенного MCP (`MCP_HOST` / `MCP_PORT` в том же `.env`).

**История диалога:** для каждого чата хранятся **до 10 последних** сообщений
(роли `user` / `assistant` / `tool`) в памяти и в `data/bot_context.db`
(путь задаётся `BOT_CONTEXT_DB_PATH`). При старте бота сессии подгружаются из
SQLite.

Перед сохранением и при чтении история **нормализуется** под требования
Chat Completions API: обрезка «в лоб» может оставить сообщения `tool` без
предшествующего `assistant` с `tool_calls`. Такие обрывки цепочки вызовов
инструментов удаляются (см. `sanitize_messages` в
`telegram_bot/conversation_store.py`), чтобы запросы к модели не завершались
ошибкой `400 invalid_request_error`.

## Инструменты MCP

| Инструмент        | Назначение                                      |
|-------------------|-------------------------------------------------|
| `list_products`   | Товары: limit/offset, сортировка, `query.category` |
| `list_categories` | Список уникальных категорий (по алфавиту)       |
| `find_product`    | Поиск по подстроке в названии без учёта регистра |
| `add_product`     | Добавить товар (имя, категория, цена)            |
| `calculate`       | Арифметика `+ - * /` и скобки без `eval` (AST)   |

Схемы инструментов отдаются сервером в формате MCP (JSON Schema).

## Структура

```
mcp_server/     — server.py, db.py, tools.py, requirements.txt
telegram_bot/   — bot.py, config.py, mcp_client.py,
                  conversation_store.py, requirements.txt
data/           — products.db, bot_context.db (создаются при работе)
```
