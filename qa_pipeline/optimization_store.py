"""Checkpoints SQLite transacionais; dados imutáveis separados do estado de controlo."""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from .corpus import fingerprint


class Store:
    def __init__(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.connection = sqlite3.connect(path, timeout=30)
        self.connection.execute("PRAGMA synchronous=FULL")
        self.connection.execute("""CREATE TABLE IF NOT EXISTS records (
            namespace TEXT NOT NULL, key TEXT NOT NULL, payload TEXT NOT NULL,
            sha256 TEXT NOT NULL, PRIMARY KEY(namespace, key))""")
        self.connection.commit()

    def get(self, namespace, key, default=None):
        row = self.connection.execute("SELECT payload,sha256 FROM records WHERE namespace=? AND key=?",
                                      (str(namespace), str(key))).fetchone()
        if row is None:
            return default
        value = json.loads(row[0])
        if fingerprint(value) != row[1]:
            raise ValueError(f"Checkpoint adulterado: {namespace}/{key}")
        return value

    def put(self, namespace, key, value, *, mutable=False):
        payload = json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)
        namespace, key = str(namespace), str(key)
        with self.connection:
            old = self.get(namespace, key)
            if old is not None and old != value and not mutable:
                raise ValueError(f"Checkpoint imutável incompatível: {namespace}/{key}")
            self.connection.execute("INSERT OR REPLACE INTO records VALUES (?,?,?,?)",
                                    (namespace, key, payload, fingerprint(value)))
        return value

    def records(self, namespace):
        keys = self.connection.execute("SELECT key FROM records WHERE namespace=? ORDER BY key",
                                       (str(namespace),)).fetchall()
        return {key: self.get(namespace, key) for (key,) in keys}

    def count(self, namespace, keys):
        wanted = {str(key) for key in keys}
        present = self.connection.execute("SELECT key FROM records WHERE namespace=?", (str(namespace),))
        return sum(key in wanted for (key,) in present)

    def close(self):
        self.connection.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
