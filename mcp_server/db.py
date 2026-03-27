"""SQLite storage for product catalog."""

from __future__ import annotations

import random
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Generator

ROOT_DIR: Path = Path(__file__).resolve().parent.parent
DATA_DIR: Path = ROOT_DIR / "data"
DB_PATH: Path = DATA_DIR / "products.db"

_CATEGORIES: tuple[str, ...] = (
    "Фрукты",
    "Овощи",
    "Молочные",
    "Бакалея",
    "Напитки",
    "Снеки",
    "Бытовая химия",
    "Электроника",
)

_ADJECTIVES: tuple[str, ...] = (
    "Свежий",
    "Отборный",
    "Премиум",
    "Домашний",
    "Натуральный",
    "Классический",
    "Лёгкий",
    "Сочный",
)

_ITEMS: tuple[str, ...] = (
    "яблоко",
    "груша",
    "помидор",
    "огурец",
    "молоко",
    "творог",
    "сыр",
    "хлеб",
    "макароны",
    "чай",
    "кофе",
    "сок",
    "печенье",
    "орехи",
    "порошок",
    "мыло",
    "наушники",
    "кабель",
)


def _make_name(rng: random.Random) -> str:
    adj: str = rng.choice(_ADJECTIVES)
    item: str = rng.choice(_ITEMS)
    suffix: int = rng.randint(1, 999)
    return f"{adj} {item} {suffix}"


def _seed_products(conn: sqlite3.Connection) -> None:
    rng: random.Random = random.Random(42)
    rows: list[tuple[str, str, float]] = []
    used: set[str] = set()
    while len(rows) < 100:
        name: str = _make_name(rng)
        if name in used:
            continue
        used.add(name)
        cat: str = rng.choice(_CATEGORIES)
        price: float = round(rng.uniform(9.99, 4999.99), 2)
        rows.append((name, cat, price))
    conn.executemany(
        "INSERT INTO products (name, category, price) VALUES (?, ?, ?)",
        rows,
    )


def init_database() -> None:
    """Create schema, seed 100 rows if table is empty."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    conn: sqlite3.Connection = sqlite3.connect(DB_PATH)
    try:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS products (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT,
                category TEXT,
                price REAL
            )
            """
        )
        cur: sqlite3.Cursor = conn.execute(
            "SELECT COUNT(*) FROM products"
        )
        count: int = int(cur.fetchone()[0])
        if count == 0:
            _seed_products(conn)
        conn.commit()
    finally:
        conn.close()


@contextmanager
def db_connection() -> Generator[sqlite3.Connection, None, None]:
    """Yield a SQLite connection with row factory."""
    conn: sqlite3.Connection = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()
