"""Verificação cross-processo do índice unificado (num processo novo, depois do rebuild)."""
from __future__ import annotations

import time
from pathlib import Path

import chromadb
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
IDX = ROOT / "data" / "rag" / "indexes" / "unified"

t0 = time.time()
client = chromadb.PersistentClient(path=str(IDX))
names = sorted(c.name for c in client.list_collections())
print(f"coleções: {names}")
for name in names:
    col = client.get_collection(name)
    n = col.count()
    print(f"\n[{name}] count() = {n}")
    if n == 0:
        continue
    got = col.get(limit=1, include=["embeddings"])
    qvec = np.array(got["embeddings"][0], dtype=np.float32)
    r = col.query(query_embeddings=[qvec], n_results=3, include=["metadatas", "distances"])
    print(f"  UNFILTERED top-3: {r['ids'][0]}")
    for theme in ("ciberseguranca", "animais"):
        rf = col.query(query_embeddings=[qvec], n_results=3, where={"theme": theme},
                       include=["metadatas", "distances"])
        print(f"  FILTERED theme={theme!r}: {len(rf['ids'][0])} hits -> {rf['ids'][0]}")
print(f"\nDone in {time.time()-t0:.1f}s")
