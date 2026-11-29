"""
database.py  (extension)
SQLite storage for registered users and their 128-d face embeddings.
Tables:  users(id, name, created_at)   embeddings(id, user_id, vector-as-JSON)
Reference face images are kept in registered_users/<name>/.
"""
import os
import re
import json
import shutil
import sqlite3
from datetime import datetime

import numpy as np

from config import DB_PATH, REGISTERED_DIR


def _connect():
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute("""CREATE TABLE IF NOT EXISTS users (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        name TEXT NOT NULL UNIQUE COLLATE NOCASE,
                        created_at TEXT NOT NULL)""")
    conn.execute("""CREATE TABLE IF NOT EXISTS embeddings (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                        vector TEXT NOT NULL)""")
    return conn


def safe_name(name):
    """Folder-safe version of a user name."""
    return re.sub(r"[^A-Za-z0-9_-]+", "_", name.strip()) or "user"


def user_dir(name):
    return os.path.join(REGISTERED_DIR, safe_name(name))


def user_exists(name):
    with _connect() as conn:
        return conn.execute("SELECT 1 FROM users WHERE name = ?", (name.strip(),)).fetchone() is not None


def add_user(name, embeddings):
    """Create a user with one or more embeddings (array of shape (n, 128)). Returns the new id."""
    name = name.strip()
    embeddings = np.atleast_2d(np.asarray(embeddings, dtype="float32"))
    if not name:
        raise ValueError("Name must not be empty")
    if len(embeddings) == 0:
        raise ValueError("At least one embedding is required")
    conn = _connect()
    try:
        with conn:
            cur = conn.execute("INSERT INTO users (name, created_at) VALUES (?, ?)",
                               (name, datetime.now().strftime("%Y-%m-%d %H:%M:%S")))
            user_id = cur.lastrowid
            conn.executemany("INSERT INTO embeddings (user_id, vector) VALUES (?, ?)",
                             [(user_id, json.dumps(e.tolist())) for e in embeddings])
        return user_id
    except sqlite3.IntegrityError:
        raise ValueError(f"A user named '{name}' is already registered")
    finally:
        conn.close()


def get_all_users():
    """List of dicts: id, name, created_at, num_embeddings."""
    conn = _connect()
    try:
        rows = conn.execute("""SELECT u.id, u.name, u.created_at, COUNT(e.id)
                               FROM users u LEFT JOIN embeddings e ON e.user_id = u.id
                               GROUP BY u.id ORDER BY u.id""").fetchall()
    finally:
        conn.close()
    return [{"id": r[0], "name": r[1], "created_at": r[2], "num_embeddings": r[3]} for r in rows]


def get_all_embeddings():
    """Dict name -> float32 array (n, 128) of that user's reference embeddings."""
    conn = _connect()
    try:
        rows = conn.execute("""SELECT u.name, e.vector FROM users u
                               JOIN embeddings e ON e.user_id = u.id ORDER BY u.id, e.id""").fetchall()
    finally:
        conn.close()
    out = {}
    for name, vec in rows:
        out.setdefault(name, []).append(json.loads(vec))
    return {n: np.array(v, dtype="float32") for n, v in out.items()}


def update_user(name, new_name=None, embeddings=None):
    """Rename a user and/or replace its embeddings. Returns True if the user exists."""
    conn = _connect()
    try:
        with conn:
            row = conn.execute("SELECT id FROM users WHERE name = ?", (name.strip(),)).fetchone()
            if row is None:
                return False
            if new_name and new_name.strip():
                conn.execute("UPDATE users SET name = ? WHERE id = ?", (new_name.strip(), row[0]))
            if embeddings is not None:
                conn.execute("DELETE FROM embeddings WHERE user_id = ?", (row[0],))
                conn.executemany("INSERT INTO embeddings (user_id, vector) VALUES (?, ?)",
                                 [(row[0], json.dumps(np.asarray(e).tolist())) for e in np.atleast_2d(embeddings)])
        return True
    except sqlite3.IntegrityError:
        raise ValueError("That name is already used by another user")
    finally:
        conn.close()


def delete_user(name):
    """Delete a user, its embeddings and its saved face images. Returns True if deleted."""
    conn = _connect()
    try:
        with conn:
            cur = conn.execute("DELETE FROM users WHERE name = ?", (name.strip(),))
            deleted = cur.rowcount > 0
    finally:
        conn.close()
    if deleted:
        shutil.rmtree(user_dir(name), ignore_errors=True)
    return deleted
