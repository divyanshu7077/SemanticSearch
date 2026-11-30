"""Content-based user profiles and persistent interaction storage."""
from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from pathlib import Path
from uuid import uuid4

import numpy as np

from semantic_search.embeddings import cosine_similarity_matrix

ACTION_WEIGHTS = {"view": 1, "like": 3, "bookmark": 4}


class InteractionStore:
    """Same relational schema in local SQLite and PostgreSQL; one connection per operation."""

    def __init__(self, path: str | Path, pg_dsn: str | None = None):
        self.path = str(path)
        self.pg_dsn = pg_dsn
        if not pg_dsn:
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        with self.connection() as conn:
            conn.execute("CREATE TABLE IF NOT EXISTS user_profiles (user_id TEXT PRIMARY KEY)")
            conn.execute("""CREATE TABLE IF NOT EXISTS user_interactions (
                user_id TEXT NOT NULL REFERENCES user_profiles(user_id) ON DELETE CASCADE,
                doc_id TEXT NOT NULL,
                action TEXT NOT NULL CHECK (action IN ('view', 'like', 'bookmark')),
                PRIMARY KEY (user_id, doc_id, action)
            )""")
            conn.execute("CREATE INDEX IF NOT EXISTS interactions_doc_idx ON user_interactions(doc_id)")

    @contextmanager
    def connection(self):
        if self.pg_dsn:
            import psycopg
            conn = psycopg.connect(self.pg_dsn)
        else:
            conn = sqlite3.connect(self.path, timeout=10)
            conn.execute("PRAGMA foreign_keys = ON")
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    def sql(self, statement: str) -> str:
        return statement.replace("?", "%s") if self.pg_dsn else statement

    def create_user(self) -> str:
        user_id = str(uuid4())
        with self.connection() as conn:
            conn.execute(self.sql("INSERT INTO user_profiles(user_id) VALUES (?)"), (user_id,))
        return user_id

    def exists(self, user_id: str) -> bool:
        with self.connection() as conn:
            return conn.execute(self.sql("SELECT 1 FROM user_profiles WHERE user_id = ?"), (user_id,)).fetchone() is not None

    def record(self, user_id: str, doc_id: str, action: str) -> None:
        with self.connection() as conn:
            conn.execute(self.sql("INSERT INTO user_interactions(user_id, doc_id, action) VALUES (?, ?, ?) ON CONFLICT DO NOTHING"), (user_id, doc_id, action))

    def history(self, user_id: str) -> list[tuple[str, str]]:
        with self.connection() as conn:
            return list(conn.execute(self.sql("SELECT doc_id, action FROM user_interactions WHERE user_id = ? ORDER BY doc_id, action"), (user_id,)).fetchall())

    def popularity(self) -> dict[str, int]:
        with self.connection() as conn:
            rows = conn.execute("""SELECT doc_id, SUM(CASE action WHEN 'bookmark' THEN 4 WHEN 'like' THEN 3 ELSE 1 END)
                FROM user_interactions GROUP BY doc_id""").fetchall()
        return dict(rows)


class PersonalRecommender:
    """Weighted centroid of interacted document embeddings; exact cosine ranking."""

    def __init__(self, doc_ids: list[str], embeddings: np.ndarray):
        self.doc_ids = doc_ids
        self.positions = {doc_id: i for i, doc_id in enumerate(doc_ids)}
        self.embeddings = embeddings

    def recommend(self, history: list[tuple[str, str]], popularity: dict[str, int], top_k: int = 10,
                  allowed_ids: set[str] | None = None) -> tuple[str, list[tuple[str, float]]]:
        weights: dict[str, int] = {}
        for doc_id, action in history:
            if doc_id in self.positions:
                weights[doc_id] = weights.get(doc_id, 0) + ACTION_WEIGHTS[action]
        candidates = [d for d in self.doc_ids if d not in weights and (allowed_ids is None or d in allowed_ids)]
        if weights:
            profile = np.average(self.embeddings[[self.positions[d] for d in weights]], axis=0, weights=list(weights.values()))
            if np.linalg.norm(profile) > 1e-8:
                scores = cosine_similarity_matrix(profile[None, :], self.embeddings)[0]
                ranked = sorted(((d, float(scores[self.positions[d]])) for d in candidates), key=lambda p: (-p[1], p[0]))
                return "personalized", ranked[:top_k]
        ranked = sorted(((d, float(popularity.get(d, 0))) for d in candidates), key=lambda p: (-p[1], p[0]))
        return "popular", ranked[:top_k]
