"""SQLite storage for cluster annotations. Plain sqlite3, no ORM."""
import sqlite3
import os

DB_PATH = os.environ.get("DATABASE_URL", "scrna.db")


def init_db():
    with _conn() as db:
        db.executescript("""
            CREATE TABLE IF NOT EXISTS annotations (
                id           INTEGER PRIMARY KEY AUTOINCREMENT,
                cluster_id   INTEGER NOT NULL UNIQUE,
                cell_type    TEXT    NOT NULL,
                annotation   TEXT    NOT NULL,
                demo_mode    INTEGER NOT NULL DEFAULT 1,
                created_at   TEXT    NOT NULL DEFAULT (datetime('now'))
            );
        """)


def upsert_annotation(cluster_id: int, cell_type: str, annotation: str, demo_mode: bool) -> int:
    with _conn() as db:
        db.execute(
            """INSERT INTO annotations (cluster_id, cell_type, annotation, demo_mode)
               VALUES (?,?,?,?)
               ON CONFLICT(cluster_id) DO UPDATE SET
                 cell_type=excluded.cell_type,
                 annotation=excluded.annotation,
                 demo_mode=excluded.demo_mode,
                 created_at=datetime('now')""",
            (cluster_id, cell_type, annotation, 1 if demo_mode else 0),
        )
        row = db.execute("SELECT id FROM annotations WHERE cluster_id=?", (cluster_id,)).fetchone()
        return row["id"]


def get_annotation(cluster_id: int) -> dict | None:
    with _conn() as db:
        row = db.execute(
            "SELECT * FROM annotations WHERE cluster_id=?", (cluster_id,)
        ).fetchone()
    return dict(row) if row else None


def list_annotations() -> list[dict]:
    with _conn() as db:
        rows = db.execute("SELECT * FROM annotations ORDER BY cluster_id").fetchall()
    return [dict(r) for r in rows]


def count_annotations() -> int:
    with _conn() as db:
        return db.execute("SELECT COUNT(*) FROM annotations").fetchone()[0]


def _conn() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    return conn
