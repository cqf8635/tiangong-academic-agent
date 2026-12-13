"""本地文献资产索引：以内容哈希统一关联原文件、图书馆位置和向量化状态。"""

from __future__ import annotations

import hashlib
import sqlite3
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Optional


class DocumentAssetRegistry:
    """Single-user local asset registry backed by SQLite/WAL for safe concurrent requests."""

    def __init__(self, db_path: Path):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_lock = threading.Lock()
        self._initialize()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=20)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA busy_timeout = 20000")
        conn.execute("PRAGMA foreign_keys = ON")
        return conn

    @contextmanager
    def _connection(self):
        conn = self._connect()
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    def _initialize(self) -> None:
        with self._init_lock, self._connection() as conn:
            conn.execute("PRAGMA journal_mode = WAL")
            conn.execute("""
                CREATE TABLE IF NOT EXISTS assets (
                    asset_id TEXT PRIMARY KEY,
                    filename TEXT NOT NULL,
                    status TEXT NOT NULL,
                    chunks_count INTEGER NOT NULL DEFAULT 0,
                    updated_at REAL NOT NULL
                )
            """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS locations (
                    path TEXT PRIMARY KEY,
                    asset_id TEXT NOT NULL,
                    kind TEXT NOT NULL,
                    size_bytes INTEGER NOT NULL,
                    mtime_ns INTEGER NOT NULL,
                    FOREIGN KEY(asset_id) REFERENCES assets(asset_id) ON DELETE CASCADE
                )
            """)
            conn.execute("CREATE INDEX IF NOT EXISTS idx_asset_locations ON locations(asset_id)")

    @staticmethod
    def _hash_file(path: Path) -> str:
        digest = hashlib.sha256()
        with path.open("rb") as source:
            for block in iter(lambda: source.read(1024 * 1024), b""):
                digest.update(block)
        return digest.hexdigest()

    @classmethod
    def asset_id_for_file(cls, file_path: str | Path) -> str:
        return cls._hash_file(Path(file_path).resolve())

    def record_file(
        self,
        file_path: str | Path,
        *,
        status: str,
        chunks_count: int = 0,
        kind: str = "upload",
    ) -> Dict[str, Any]:
        path = Path(file_path).resolve()
        stat = path.stat()
        asset_id = self._hash_file(path)
        now = time.time()
        with self._connection() as conn:
            conn.execute("BEGIN IMMEDIATE")
            conn.execute(
                """INSERT INTO assets(asset_id, filename, status, chunks_count, updated_at)
                   VALUES(?, ?, ?, ?, ?)
                   ON CONFLICT(asset_id) DO UPDATE SET
                     filename=excluded.filename, status=excluded.status,
                     chunks_count=excluded.chunks_count, updated_at=excluded.updated_at""",
                (asset_id, path.name, status, max(0, int(chunks_count)), now),
            )
            conn.execute(
                """INSERT INTO locations(path, asset_id, kind, size_bytes, mtime_ns)
                   VALUES(?, ?, ?, ?, ?)
                   ON CONFLICT(path) DO UPDATE SET asset_id=excluded.asset_id,
                     kind=excluded.kind, size_bytes=excluded.size_bytes, mtime_ns=excluded.mtime_ns""",
                (str(path), asset_id, kind, stat.st_size, stat.st_mtime_ns),
            )
        return {
            "asset_id": asset_id,
            "filename": path.name,
            "status": status,
            "chunks_count": max(0, int(chunks_count)),
        }

    def attach_location(self, file_path: str | Path, asset_id: str, *, kind: str) -> bool:
        path = Path(file_path).resolve()
        if not path.is_file():
            return False
        stat = path.stat()
        with self._connection() as conn:
            conn.execute("BEGIN IMMEDIATE")
            exists = conn.execute("SELECT 1 FROM assets WHERE asset_id=?", (asset_id,)).fetchone()
            if not exists:
                return False
            conn.execute(
                """INSERT INTO locations(path, asset_id, kind, size_bytes, mtime_ns)
                   VALUES(?, ?, ?, ?, ?)
                   ON CONFLICT(path) DO UPDATE SET asset_id=excluded.asset_id,
                     kind=excluded.kind, size_bytes=excluded.size_bytes, mtime_ns=excluded.mtime_ns""",
                (str(path), asset_id, kind, stat.st_size, stat.st_mtime_ns),
            )
        return True

    def get_path(self, file_path: str | Path) -> Optional[Dict[str, Any]]:
        path = Path(file_path).resolve()
        return self.get_paths([path]).get(str(path))

    def get_paths(self, file_paths: list[str | Path]) -> Dict[str, Dict[str, Any]]:
        stat_by_path: Dict[str, tuple[int, int]] = {}
        for raw_path in file_paths:
            path = Path(raw_path).resolve()
            try:
                stat = path.stat()
            except OSError:
                continue
            stat_by_path[str(path)] = (stat.st_size, stat.st_mtime_ns)

        if not stat_by_path:
            return {}

        results: Dict[str, Dict[str, Any]] = {}
        path_keys = list(stat_by_path.keys())
        batch_size = 500
        with self._connection() as conn:
            for start in range(0, len(path_keys), batch_size):
                batch = path_keys[start : start + batch_size]
                placeholders = ",".join("?" for _ in batch)
                rows = conn.execute(
                    f"""SELECT l.path, a.asset_id, a.filename, a.status, a.chunks_count,
                               l.kind, l.size_bytes, l.mtime_ns
                        FROM locations l JOIN assets a USING(asset_id)
                        WHERE l.path IN ({placeholders})""",
                    batch,
                ).fetchall()
                for row in rows:
                    p_str = row["path"]
                    expected = stat_by_path.get(p_str)
                    if expected and row["size_bytes"] == expected[0] and row["mtime_ns"] == expected[1]:
                        item = dict(row)
                        item.pop("path", None)
                        results[p_str] = item
        return results

    def set_asset_status(self, asset_id: str, status: str, chunks_count: int = 0) -> None:
        with self._connection() as conn:
            conn.execute(
                "UPDATE assets SET status=?, chunks_count=?, updated_at=? WHERE asset_id=?",
                (status, max(0, int(chunks_count)), time.time(), asset_id),
            )


BASE_DIR = Path(__file__).resolve().parent
document_asset_registry = DocumentAssetRegistry(BASE_DIR / "uploads" / ".document_assets.sqlite3")
