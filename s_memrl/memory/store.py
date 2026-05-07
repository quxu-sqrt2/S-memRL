from __future__ import annotations

from pathlib import Path
from typing import Iterable
import json
import sqlite3

from .schema import MemoryItem, MemoryTier, utc_now_iso


class SQLiteMemoryStore:
    """SQLite-backed memory store for reproducible local experiments."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def add(self, item: MemoryItem) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO memories (
                    memory_id, role, intent, experience, q_private, q_social, tier,
                    source_task_id, source_agent_id, tags_json, metadata_json,
                    created_at, updated_at, visits
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                self._item_to_row(item),
            )

    def upsert(self, item: MemoryItem) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO memories (
                    memory_id, role, intent, experience, q_private, q_social, tier,
                    source_task_id, source_agent_id, tags_json, metadata_json,
                    created_at, updated_at, visits
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(memory_id) DO UPDATE SET
                    role = excluded.role,
                    intent = excluded.intent,
                    experience = excluded.experience,
                    q_private = excluded.q_private,
                    q_social = excluded.q_social,
                    tier = excluded.tier,
                    source_task_id = excluded.source_task_id,
                    source_agent_id = excluded.source_agent_id,
                    tags_json = excluded.tags_json,
                    metadata_json = excluded.metadata_json,
                    updated_at = excluded.updated_at,
                    visits = excluded.visits
                """,
                self._item_to_row(item),
            )

    def get(self, memory_id: str) -> MemoryItem:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM memories WHERE memory_id = ?", (memory_id,)
            ).fetchone()
        if row is None:
            raise KeyError(f"Memory not found: {memory_id}")
        return self._row_to_item(row)

    def list_all(self) -> list[MemoryItem]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM memories ORDER BY memory_id").fetchall()
        return [self._row_to_item(row) for row in rows]

    def list_visible(self, role: str) -> list[MemoryItem]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM memories
                WHERE tier = 'SHARED' OR role = ?
                ORDER BY memory_id
                """,
                (role,),
            ).fetchall()
        return [self._row_to_item(row) for row in rows]

    def update_q(
        self,
        memory_id: str,
        *,
        r_private: float | None = None,
        r_social: float | None = None,
        lr_private: float = 0.3,
        lr_social: float = 0.3,
    ) -> MemoryItem:
        item = self.get(memory_id)
        if r_private is not None:
            item.q_private = _ema_update(item.q_private, r_private, lr_private)
        if r_social is not None:
            item.q_social = _ema_update(item.q_social, r_social, lr_social)
        item.visits += 1
        item.updated_at = utc_now_iso()
        self.upsert(item)
        return item

    def promote_shared(
        self,
        *,
        social_threshold: float,
        min_visits: int,
    ) -> list[MemoryItem]:
        promoted: list[MemoryItem] = []
        for item in self.list_all():
            if (
                item.tier == "PRIVATE"
                and item.q_social >= social_threshold
                and item.visits >= min_visits
            ):
                item.tier = "SHARED"
                item.updated_at = utc_now_iso()
                self.upsert(item)
                promoted.append(item)
        return promoted

    def demote_low_social(
        self,
        *,
        social_threshold: float,
        tag: str = "low_social_utility",
    ) -> list[MemoryItem]:
        demoted: list[MemoryItem] = []
        for item in self.list_all():
            if item.q_social <= social_threshold:
                changed = False
                if item.tier != "PRIVATE":
                    item.tier = "PRIVATE"
                    changed = True
                if tag not in item.tags:
                    item.tags.append(tag)
                    changed = True
                if changed:
                    item.updated_at = utc_now_iso()
                    self.upsert(item)
                    demoted.append(item)
        return demoted

    def export_jsonl_records(self) -> Iterable[dict]:
        for item in self.list_all():
            yield item.to_dict()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS memories (
                    memory_id TEXT PRIMARY KEY,
                    role TEXT NOT NULL,
                    intent TEXT NOT NULL,
                    experience TEXT NOT NULL,
                    q_private REAL NOT NULL DEFAULT 0.0,
                    q_social REAL NOT NULL DEFAULT 0.0,
                    tier TEXT NOT NULL DEFAULT 'PRIVATE',
                    source_task_id TEXT,
                    source_agent_id TEXT,
                    tags_json TEXT NOT NULL DEFAULT '[]',
                    metadata_json TEXT NOT NULL DEFAULT '{}',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    visits INTEGER NOT NULL DEFAULT 0
                )
                """
            )

    @staticmethod
    def _item_to_row(item: MemoryItem) -> tuple:
        return (
            item.memory_id,
            item.role,
            item.intent,
            item.experience,
            item.q_private,
            item.q_social,
            item.tier,
            item.source_task_id,
            item.source_agent_id,
            json.dumps(item.tags, ensure_ascii=False),
            json.dumps(item.metadata, ensure_ascii=False, sort_keys=True),
            item.created_at,
            item.updated_at,
            item.visits,
        )

    @staticmethod
    def _row_to_item(row: sqlite3.Row) -> MemoryItem:
        return MemoryItem(
            memory_id=row["memory_id"],
            role=row["role"],
            intent=row["intent"],
            experience=row["experience"],
            q_private=row["q_private"],
            q_social=row["q_social"],
            tier=_coerce_tier(row["tier"]),
            source_task_id=row["source_task_id"],
            source_agent_id=row["source_agent_id"],
            tags=json.loads(row["tags_json"]),
            metadata=json.loads(row["metadata_json"]),
            created_at=row["created_at"],
            updated_at=row["updated_at"],
            visits=row["visits"],
        )


def _ema_update(old: float, reward: float, learning_rate: float) -> float:
    if not 0 <= learning_rate <= 1:
        raise ValueError("learning_rate must be in [0, 1]")
    return float(old) + float(learning_rate) * (float(reward) - float(old))


def _coerce_tier(value: str) -> MemoryTier:
    if value not in {"PRIVATE", "SHARED"}:
        raise ValueError(f"Invalid memory tier in database: {value}")
    return value  # type: ignore[return-value]

