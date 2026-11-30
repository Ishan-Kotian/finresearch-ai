import json
import sqlite3

from pathlib import Path
from datetime import datetime, timezone


class JudgmentCheckpointStore:

    def __init__(self, path):

        self.path = Path(path)

        self.path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        self.connection = sqlite3.connect(
            self.path,
            timeout=30,
        )

        self.connection.execute(
            "PRAGMA journal_mode=WAL"
        )

        self.connection.execute(
            "PRAGMA synchronous=FULL"
        )

        self.initialize()

    def initialize(self):

        self.connection.executescript("""
            CREATE TABLE IF NOT EXISTS run_metadata (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS judgments (
                query_id TEXT NOT NULL,
                chunk_id TEXT NOT NULL,
                payload TEXT NOT NULL,
                created_at TEXT NOT NULL,
                PRIMARY KEY (query_id, chunk_id)
            );

            CREATE TABLE IF NOT EXISTS failures (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                query_id TEXT NOT NULL,
                chunk_id TEXT NOT NULL,
                error_type TEXT NOT NULL,
                error_message TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
        """)

        self.connection.commit()

    def validate_run_identity(self, identity):

        serialized = json.dumps(
            identity,
            sort_keys=True,
            ensure_ascii=False,
        )

        with self.connection:

            self.connection.execute(
                """
                INSERT OR IGNORE INTO run_metadata
                (key, value)
                VALUES ('identity', ?)
                """,
                (serialized,),
            )

            existing = self.connection.execute(
                """
                SELECT value
                FROM run_metadata
                WHERE key = 'identity'
                """
            ).fetchone()

            if existing[0] != serialized:

                raise ValueError(
                    "Run identity mismatch. "
                    "Use a new checkpoint directory."
                )

    def save_judgment(self, judgment):

        payload = json.dumps(
            judgment,
            ensure_ascii=False,
            allow_nan=False,
        )

        with self.connection:

            self.connection.execute(
                """
                INSERT INTO judgments (
                    query_id,
                    chunk_id,
                    payload,
                    created_at
                )
                VALUES (?, ?, ?, ?)
                """,
                (
                    judgment["query_id"],
                    judgment["chunk_id"],
                    payload,
                    datetime.now(
                        timezone.utc
                    ).isoformat(),
                ),
            )

    def save_failure(
        self,
        query_id,
        chunk_id,
        error,
    ):

        with self.connection:

            self.connection.execute(
                """
                INSERT INTO failures (
                    query_id,
                    chunk_id,
                    error_type,
                    error_message,
                    created_at
                )
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    query_id,
                    chunk_id,
                    type(error).__name__,
                    str(error),
                    datetime.now(
                        timezone.utc
                    ).isoformat(),
                ),
            )

    def completed_keys(self):

        rows = self.connection.execute(
            """
            SELECT query_id, chunk_id
            FROM judgments
            """
        ).fetchall()

        return set(rows)

    def load_judgments(self):

        rows = self.connection.execute(
            """
            SELECT payload
            FROM judgments
            ORDER BY query_id, chunk_id
            """
        ).fetchall()

        return [
            json.loads(row[0])
            for row in rows
        ]

    def count_failures(self):

        return self.connection.execute(
            "SELECT COUNT(*) FROM failures"
        ).fetchone()[0]

    def count_completed(self):

        return self.connection.execute(
            "SELECT COUNT(*) FROM judgments"
        ).fetchone()[0]

    def close(self):

        self.connection.close()

    def __enter__(self):

        return self

    def __exit__(
        self,
        exc_type,
        exc_value,
        traceback,
    ):

        self.close()
