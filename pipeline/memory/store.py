"""Persistent memory: Markdown files are the source of truth, SQLite the index.

The plan's memory design, phase 4:

    ~/.agent/memory/
      profile.md        name, preferences, habits
      facts/*.md        learned facts, one file per key
      projects/*.md     per-project notes
      sessions/<date>.md   conversation summaries, appended blocks

Why Markdown is the store of record: the user can read, edit, delete and back
up their own memory with any editor, it survives a wiped database, and it is
the calibration set for every future memory-restoration experiment (destroy
the index, rebuild, diff). The SQLite index is a cache — deletable at any
time, rebuilt from the Markdown on first use.

Search today: SQLite FTS5 keyword ranking (bm25). The store's public API is
kept embedding-agnostic so a vector backend (sqlite-vec + a small embedder)
can replace the ranking function without touching callers. That upgrade is a
swap inside ``MemoryStore.search``, not a schema change to anyone else.
"""

from __future__ import annotations

import os
import re
import sqlite3
import time
from pathlib import Path

FRONTMATTER_KEYS = ("key", "source", "updated")
PROFILE_CAP = 1600


def default_memory_root() -> Path:
    env = os.environ.get("AGENT_MEMORY_DIR", "").strip()
    if env:
        return Path(env).expanduser()
    return Path.home() / ".agent" / "memory"


def _slug(key: str) -> str:
    text = re.sub(r"[^a-z0-9]+", "-", str(key).strip().lower()).strip("-")
    return text[:60] or "untitled"


def _now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


class MemoryStore:
    """Read/write/query over the Markdown memory trees."""

    def __init__(self, root: Path | str | None = None):
        self.root = Path(root) if root else default_memory_root()
        self.db_path = self.root / ".index.sqlite3"
        for sub in ("facts", "projects", "sessions"):
            (self.root / sub).mkdir(parents=True, exist_ok=True)
        if not (self.root / "profile.md").exists():
            self._write_profile_template()

    # -- layout helpers ----------------------------------------------------

    @property
    def profile_path(self) -> Path:
        return self.root / "profile.md"

    def _dir_for(self, kind: str) -> Path:
        if kind not in ("facts", "projects"):
            raise ValueError(f"kind must be facts or projects, got {kind!r}")
        return self.root / kind

    def _write_profile_template(self) -> None:
        self.profile_path.write_text(
            "# Profile\n\n"
            "## Name\n\n(unknown)\n\n"
            "## Preferences\n\n(nothing learned yet)\n\n"
            "## Habits\n\n(nothing learned yet)\n",
            encoding="utf-8",
        )

    # -- frontmatter -------------------------------------------------------

    @staticmethod
    def _frontmatter(value: str, key: str, source: str) -> str:
        return (
            "---\n"
            f"key: {key}\n"
            f"source: {source}\n"
            f"updated: {_now_iso()}\n"
            "---\n\n"
            f"{value.strip()}\n"
        )

    @staticmethod
    def _parse_frontmatter(text: str) -> tuple[dict, str]:
        if not text.startswith("---"):
            return {}, text
        lines = text.splitlines()
        meta: dict[str, str] = {}
        body: list[str] = []
        closed = False
        for i, line in enumerate(lines[1:], start=1):
            if line.strip() == "---":
                body = lines[i + 1:]
                closed = True
                break
            if ":" in line:
                k, _, v = line.partition(":")
                if k.strip() in FRONTMATTER_KEYS:
                    meta[k.strip()] = v.strip()
        return (meta if closed else {}), "\n".join(body).strip()

    # -- write path --------------------------------------------------------

    def upsert_fact(self, key: str, value: str, *, source: str = "user",
                    kind: str = "facts") -> Path:
        """Store one fact (or project note) as a Markdown file, then reindex it.

        The user-facing key is preserved verbatim in frontmatter; the filename
        is a slug so keys stay filesystem-friendly. Deleting memory means
        deleting the file; the index follows on the next rebuild.
        """
        key = str(key).strip()
        if "\n" in key:
            raise ValueError("key must be a single line")
        d = self._dir_for(kind)
        path = d / f"{_slug(key)}.md"
        existed = path.exists()
        old = None
        if existed:
            meta, old = self._parse_frontmatter(path.read_text(encoding="utf-8"))
        path.write_text(self._frontmatter(value, key, source), encoding="utf-8")
        self._index_one(path, kind, key, value)
        return path

    def delete_fact(self, key: str, *, kind: str = "facts") -> bool:
        path = self._dir_for(kind) / f"{_slug(key)}.md"
        if not path.exists():
            return False
        path.unlink()
        self._drop_index_row(str(path))
        return True

    def add_session(self, summary: str, when: float | None = None) -> Path:
        """Append one conversation summary block under sessions/<date>.md."""
        stamp = time.gmtime(when if when is not None else time.time())
        date = time.strftime("%Y-%m-%d", stamp)
        path = self.root / "sessions" / f"{date}.md"
        block = (
            f"\n## {time.strftime('%H:%M', stamp)} UTC\n\n{summary.strip()}\n"
        )
        if not path.exists():
            block = f"# {date}\n{block.lstrip()}"
        with path.open("a", encoding="utf-8") as fh:
            fh.write(block)
        self._index_one(path, "sessions", date, path.read_text(encoding="utf-8"))
        return path

    # -- read path ---------------------------------------------------------

    def get(self, key: str, *, kind: str = "facts") -> str | None:
        path = self._dir_for(kind) / f"{_slug(key)}.md"
        if not path.exists():
            return None
        meta, value = self._parse_frontmatter(path.read_text(encoding="utf-8"))
        return value

    def keys(self, *, kind: str = "facts") -> list[str]:
        out = []
        for path in sorted(self._dir_for(kind).glob("*.md")):
            meta, _ = self._parse_frontmatter(path.read_text(encoding="utf-8"))
            out.append(meta.get("key") or path.stem)
        return out

    def profile_summary(self) -> str:
        return self.profile_path.read_text(encoding="utf-8").strip()[:PROFILE_CAP]

    # -- search ------------------------------------------------------------

    def search(self, text: str, k: int = 5) -> list[dict]:
        """Rank memory against a user message.

        v1: FTS5 full-text match (bm25) when available, token-overlap scan
        otherwise. Vector replacement point: same contract, different scoring.
        Returns little dicts: key, kind, path, score, snippet.
        """
        self._ensure_index()
        tokens = [w for w in re.findall(r"\w+", text) if len(w) > 2][:12]
        if not tokens:
            return []
        with sqlite3.connect(self.db_path) as conn:
            if _fts5_supported(conn):
                match = " OR ".join(f'"{t}"' for t in tokens)
                rows = conn.execute(
                    "SELECT key, kind, path, snippet(docs_fts, 1, '[', ']', '…', 12) AS snip,"
                    "       bm25(docs_fts) AS score"
                    "  FROM docs_fts WHERE docs_fts MATCH ?"
                    "  ORDER BY rank LIMIT ?", (match, k)).fetchall()
                return [{"key": r[0], "kind": r[1], "path": r[2],
                         "score": round(-r[4], 4), "snippet": r[3]} for r in rows]
            # Fallback: linear scan with token overlap.
            low = [t.lower() for t in tokens]
            rows = conn.execute("SELECT key, kind, path, value FROM docs").fetchall()
            scored = []
            for key, kind, path, value in rows:
                hay = f"{key} {value}".lower()
                hits = sum(1 for t in low if t in hay)
                if hits:
                    idx = hay.find(low[0])
                    snippet = hay[max(0, idx - 40): idx + 120]
                    scored.append({"key": key, "kind": kind, "path": path,
                                   "score": hits, "snippet": snippet})
            scored.sort(key=lambda r: -r["score"])
            return scored[:k]

    # -- index ---------------------------------------------------------------

    def _ensure_index(self) -> None:
        """Rebuild the disposable index if it is missing or stale."""
        files = [p for p in self.root.rglob("*.md") if ".index" not in p.name]
        stale = False
        if not self.db_path.exists():
            stale = True
        else:
            with sqlite3.connect(self.db_path) as conn:
                if not conn.execute("SELECT 1 FROM sqlite_master WHERE name='docs'").fetchone():
                    stale = True
                else:
                    have = conn.execute("SELECT COUNT(*), IFNULL(MAX(path),'') FROM docs"
                                        ).fetchone()
                    paths = sorted(str(p) for p in files)
                    if have[0] != len(paths) or have[1] not in paths:
                        stale = True
        if stale:
            self.reindex()

    def reindex(self) -> int:
        """Full rebuild: scan every Markdown file, refill the cache tables."""
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("CREATE TABLE IF NOT EXISTS docs ("
                         "path TEXT PRIMARY KEY, kind TEXT, key TEXT, value TEXT)")
            if _fts5_supported(conn):
                conn.execute("DROP TABLE IF EXISTS docs_fts")
                conn.execute(
                    "CREATE VIRTUAL TABLE docs_fts USING fts5("
                    "key, value, path UNINDEXED, kind UNINDEXED, "
                    "tokenize='unicode61 remove_diacritics 2')")
            conn.execute("DELETE FROM docs")
            if _fts5_supported(conn):
                conn.execute("DELETE FROM docs_fts")
            n = 0
            for path in sorted(self.root.rglob("*.md")):
                kind = "profile" if path.name == "profile.md" else path.parent.name
                key = path.stem
                text = path.read_text(encoding="utf-8")
                meta, body = self._parse_frontmatter(text)
                if meta.get("key"):
                    key = meta["key"]
                if kind == "sessions":
                    value = text
                else:
                    value = body
                conn.execute("INSERT OR REPLACE INTO docs VALUES (?,?,?,?)",
                             (str(path), kind, key, value))
                if _fts5_supported(conn):
                    conn.execute("INSERT INTO docs_fts VALUES (?,?,?,?)",
                                 (key, value, str(path), kind))
                n += 1
            conn.commit()
        return n

    def _index_one(self, path: Path, kind: str, key: str, value: str) -> None:
        self._ensure_index()
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("INSERT OR REPLACE INTO docs VALUES (?,?,?,?)",
                         (str(path), kind, key, value))
            if _fts5_supported(conn):
                # FTS5 has no unique constraint: an upsert of an existing
                # fact must drop its old row or search returns duplicates.
                conn.execute("DELETE FROM docs_fts WHERE path=?", (str(path),))
                conn.execute("INSERT INTO docs_fts VALUES (?,?,?,?)",
                             (key, value, str(path), kind))
            conn.commit()

    def _drop_index_row(self, path: str) -> None:
        if not self.db_path.exists():
            return
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("DELETE FROM docs WHERE path=?", (path,))
            if _fts5_supported(conn):
                conn.execute("DELETE FROM docs_fts WHERE path=?", (path,))
            conn.commit()

    def stats(self) -> dict:
        self._ensure_index()
        files = [p for p in self.root.rglob("*.md") if ".index" not in p.name]
        indexed = 0
        fts = False
        if self.db_path.exists():
            with sqlite3.connect(self.db_path) as conn:
                row = conn.execute("SELECT COUNT(*) FROM docs").fetchone()
                indexed = row[0] if row else 0
                fts = _fts5_supported(conn)
        return {"root": str(self.root), "md_files": len(files),
                "indexed": indexed, "fts5": fts}


_FT_CACHE: dict[sqlite3.Connection, bool] = {}


def _fts5_supported(conn: sqlite3.Connection) -> bool:
    if conn in _FT_CACHE:
        return _FT_CACHE[conn]
    try:
        conn.execute("CREATE VIRTUAL TABLE IF NOT EXISTS _fts_probe USING fts5(x)")
        conn.execute("DROP TABLE _fts_probe")
        conn.commit()
        ok = True
    except sqlite3.DatabaseError:
        ok = False
    _FT_CACHE[conn] = ok
    return ok
