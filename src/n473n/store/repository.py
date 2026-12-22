"""SQLite persistence for risk scores and investigation reports."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd


class Repository:
    """Small SQLite store for scores and investigation reports."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._connection = sqlite3.connect(self.path, check_same_thread=False)
        self._connection.row_factory = sqlite3.Row
        self._connection.execute("PRAGMA journal_mode=WAL")
        self._connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS scores (
                account_id TEXT PRIMARY KEY,
                payload TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS reports (
                account_id TEXT PRIMARY KEY,
                payload TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            """
        )
        self._connection.commit()

    def save_score(self, account_id: str, payload: dict[str, Any]) -> None:
        self._connection.execute(
            "INSERT INTO scores (account_id, payload, updated_at) VALUES (?, ?, ?) "
            "ON CONFLICT(account_id) DO UPDATE SET payload=excluded.payload, updated_at=excluded.updated_at",
            (account_id, json.dumps(payload, default=str), self._now()),
        )
        self._connection.commit()

    def save_scores(self, scores: pd.DataFrame) -> None:
        if scores.empty:
            return
        records = []
        for row in scores.to_dict(orient="records"):
            account_id = str(row.get("account_id"))
            records.append(
                (
                    account_id,
                    json.dumps(row, default=str),
                    self._now(),
                )
            )
        self._connection.executemany(
            "INSERT INTO scores (account_id, payload, updated_at) VALUES (?, ?, ?) "
            "ON CONFLICT(account_id) DO UPDATE SET payload=excluded.payload, updated_at=excluded.updated_at",
            records,
        )
        self._connection.commit()

    def get_score(self, account_id: str) -> dict[str, Any] | None:
        row = self._connection.execute(
            "SELECT payload FROM scores WHERE account_id = ?", (account_id,)
        ).fetchone()
        return json.loads(row["payload"]) if row else None

    def save_report(self, account_id: str, payload: dict[str, Any]) -> None:
        self._connection.execute(
            "INSERT INTO reports (account_id, payload, updated_at) VALUES (?, ?, ?) "
            "ON CONFLICT(account_id) DO UPDATE SET payload=excluded.payload, updated_at=excluded.updated_at",
            (account_id, json.dumps(payload, default=str), self._now()),
        )
        self._connection.commit()

    def get_report(self, account_id: str) -> dict[str, Any] | None:
        row = self._connection.execute(
            "SELECT payload FROM reports WHERE account_id = ?", (account_id,)
        ).fetchone()
        return json.loads(row["payload"]) if row else None

    def close(self) -> None:
        self._connection.close()

    @staticmethod
    def _now() -> str:
        return datetime.now(timezone.utc).isoformat()
