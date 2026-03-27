"""Product queries and safe arithmetic (AST-only, no eval)."""

from __future__ import annotations

import ast
import operator
import sqlite3
from typing import Any

from db import db_connection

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


def list_products() -> list[dict[str, Any]]:
    """Return all products as dicts."""
    with db_connection() as conn:
        cur: sqlite3.Cursor = conn.execute(
            "SELECT id, name, category, price FROM products ORDER BY id"
        )
        rows: list[dict[str, Any]] = []
        for row in cur.fetchall():
            rows.append(
                {
                    "id": int(row["id"]),
                    "name": str(row["name"]),
                    "category": str(row["category"]),
                    "price": float(row["price"]),
                }
            )
        return rows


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
            """
            SELECT id, name, category, price FROM products
            WHERE lower(name) LIKE ?
            ORDER BY id
            """,
            (f"%{needle}%",),
        )
        out: list[dict[str, Any]] = []
        for row in cur.fetchall():
            out.append(
                {
                    "id": int(row["id"]),
                    "name": str(row["name"]),
                    "category": str(row["category"]),
                    "price": float(row["price"]),
                }
            )
        return out


def add_product_row(
    name: str,
    category: str,
    price: float,
) -> dict[str, Any]:
    """Insert a product and return the new row."""
    clean_name: str = name.strip()
    clean_cat: str = category.strip()
    if not clean_name or not clean_cat:
        msg = "Имя и категория не могут быть пустыми"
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
