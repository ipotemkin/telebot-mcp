"""Product queries and safe arithmetic (AST-only, no eval)."""

from __future__ import annotations

import ast
import operator
import sqlite3
from typing import Any

from db import db_connection

_MAX_LIST_LIMIT: int = 500
_SORT_FIELDS: frozenset[str] = frozenset(
    {"id", "name", "category", "price"},
)

_BINOPS: dict[type[ast.operator], Any] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
}
_UNARY: dict[type[ast.unaryop], Any] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


def _eval_num(node: ast.expr) -> float:
    if isinstance(node, ast.Constant):
        val: Any = node.value
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            return float(val)
        msg: str = "Допустимы только числа"
        raise ValueError(msg)
    if isinstance(node, ast.UnaryOp):
        op_fn: Any | None = _UNARY.get(type(node.op))
        if op_fn is None:
            msg = "Недопустимая унарная операция"
            raise ValueError(msg)
        return float(op_fn(_eval_num(node.operand)))
    if isinstance(node, ast.BinOp):
        left: float = _eval_num(node.left)
        right: float = _eval_num(node.right)
        fn: Any | None = _BINOPS.get(type(node.op))
        if fn is None:
            msg = "Недопустимая бинарная операция"
            raise ValueError(msg)
        if isinstance(node.op, ast.Div) and right == 0.0:
            msg = "Деление на ноль"
            raise ValueError(msg)
        return float(fn(left, right))
    msg = "Недопустимое выражение"
    raise ValueError(msg)


def calculate_expression(expression: str) -> float:
    """Parse and evaluate a numeric expression (+ - * / parentheses)."""
    stripped: str = expression.strip()
    if not stripped:
        msg = "Пустое выражение"
        raise ValueError(msg)
    tree: ast.Module = ast.parse(stripped, mode="eval")
    if len(tree.body) != 1 or not isinstance(tree.body[0], ast.Expr):
        msg = "Ожидается одно выражение"
        raise ValueError(msg)
    return _eval_num(tree.body[0].value)


def _parse_order(sorting: str | None) -> tuple[str, str]:
    """Whitelist column and ASC/DESC; default id ASC."""
    if sorting is None:
        return ("id", "ASC")
    raw: str = sorting.strip()
    if not raw:
        return ("id", "ASC")
    rev: bool = raw.startswith("-")
    key: str = raw[1:].strip() if rev else raw
    if key not in _SORT_FIELDS:
        msg = f"Недопустимое поле сортировки: {key}"
        raise ValueError(msg)
    direction: str = "DESC" if rev else "ASC"
    return (key, direction)


def _normalize_category_filter(
    query: dict[str, Any] | None,
) -> str | None:
    """Return category filter or None; validate keys."""
    if not query:
        return None
    extra: set[str] = set(query.keys()) - {"category"}
    if extra:
        msg = f"Неизвестные ключи query: {sorted(extra)}"
        raise ValueError(msg)
    raw: Any = query.get("category")
    if raw is None:
        return None
    cat: str = str(raw).strip()
    if not cat:
        return None
    return cat


def _row_to_product(row: sqlite3.Row) -> dict[str, Any]:
    return {
        "id": int(row["id"]),
        "name": str(row["name"]),
        "category": str(row["category"]),
        "price": float(row["price"]),
    }


def _slice_by_limit_offset(
    rows: list[dict[str, Any]],
    limit: int,
    offset: int,
) -> list[dict[str, Any]]:
    """Apply offset/limit on already prepared product rows."""
    start: int = offset
    end: int = offset + limit
    return rows[start:end]


def list_products(
    limit: int = 10,
    offset: int = 0,
    sorting: str | None = None,
    query: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """
    Return products with pagination, ORDER BY, optional category filter.

    sorting: "name" ASC, "-name" DESC; поля id, name, category, price.
    query: category — регистронезависимое имя категории в базе.
    """
    if limit < 1:
        msg = "limit должен быть >= 1"
        raise ValueError(msg)
    if offset < 0:
        msg = "offset должен быть >= 0"
        raise ValueError(msg)
    lim: int = min(limit, _MAX_LIST_LIMIT)
    col: str
    direction: str
    col, direction = _parse_order(sorting)
    category_eq: str | None = _normalize_category_filter(query)
    parts: list[str] = [
        "SELECT id, name, category, price FROM products",
    ]
    params: list[Any] = []
    if category_eq is not None:
        # SQLite lower()/NOCASE do not reliably case-fold Cyrillic.
        # For robust matching use Python casefold after fetch.
        pass
    parts.append(f"ORDER BY {col} {direction}")
    if category_eq is None:
        parts.append("LIMIT ? OFFSET ?")
        params.append(lim)
        params.append(offset)
    sql: str = " ".join(parts)
    with db_connection() as conn:
        cur: sqlite3.Cursor = conn.execute(sql, params)
        rows: list[dict[str, Any]] = [
            _row_to_product(row) for row in cur.fetchall()
        ]
    if category_eq is None:
        return rows
    filtered: list[dict[str, Any]] = [
        row
        for row in rows
        if row["category"].casefold() == category_eq.casefold()
    ]
    return _slice_by_limit_offset(filtered, lim, offset)


def list_product_categories() -> list[str]:
    """Return distinct product categories, sorted alphabetically (casefold)."""
    with db_connection() as conn:
        cur: sqlite3.Cursor = conn.execute(
            "SELECT DISTINCT category FROM products"
        )
        names: list[str] = [
            str(row["category"]) for row in cur.fetchall()
        ]
    return sorted(names, key=str.casefold)


def find_products_by_name(name: str) -> list[dict[str, Any]]:
    """Return products whose name contains the given substring (casefold)."""
    needle: str = name.strip().casefold()
    if not needle:
        return []
    with db_connection() as conn:
        cur: sqlite3.Cursor = conn.execute(
            "SELECT id, name, category, price FROM products ORDER BY id",
        )
        all_rows: list[dict[str, Any]] = [
            _row_to_product(row) for row in cur.fetchall()
        ]
    return [row for row in all_rows if needle in row["name"].casefold()]


def add_product_row(
    name: str,
    category: str,
    price: float,
) -> dict[str, Any]:
    """Insert a product and return the new row."""
    clean_name: str = name.strip()
    clean_cat: str = category.strip()
    if not clean_name or not clean_cat:
        msg = "Имя и категория обязательны"
        raise ValueError(msg)
    if price < 0:
        msg = "Цена не может быть отрицательной"
        raise ValueError(msg)
    with db_connection() as conn:
        cur: sqlite3.Cursor = conn.execute(
            """
            INSERT INTO products (name, category, price)
            VALUES (?, ?, ?)
            """,
            (clean_name, clean_cat, round(price, 2)),
        )
        new_id: int = int(cur.lastrowid)
        return {
            "id": new_id,
            "name": clean_name,
            "category": clean_cat,
            "price": round(price, 2),
        }
