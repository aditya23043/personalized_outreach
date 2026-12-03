import json
import sqlite3
from pathlib import Path

DB_PATH = Path(__file__).resolve().parent / "runs.db"


def connect():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    with connect() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS runs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                prospect_name TEXT NOT NULL,
                company TEXT NOT NULL,
                status TEXT NOT NULL,
                payload TEXT NOT NULL
            )
        """)


def save_run(data: dict, run_id: int | None = None) -> int:
    payload = json.dumps(data, ensure_ascii=False)
    p = data["prospect"]
    with connect() as conn:
        if run_id:
            conn.execute("UPDATE runs SET status=?, payload=? WHERE id=?",
                         (data["status"], payload, run_id))
            return run_id
        cur = conn.execute(
            "INSERT INTO runs(created_at, prospect_name, company, status, payload) VALUES(?,?,?,?,?)",
            (data["created_at"], p["name"], p["company"], data["status"], payload),
        )
        return cur.lastrowid


def list_runs() -> list[dict]:
    with connect() as conn:
        rows = conn.execute("SELECT * FROM runs ORDER BY id DESC LIMIT 50").fetchall()
    output = []
    for row in rows:
        payload = json.loads(row["payload"])
        output.append({
            "id": row["id"], "prospect_name": row["prospect_name"],
            "company": row["company"], "status": row["status"],
            "created_at": row["created_at"],
            "summary": f"{len(payload.get('signals', []))} signals researched",
            "draft": payload.get("draft", {}),
        })
    return output
