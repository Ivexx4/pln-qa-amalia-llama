"""Hold the client open so the Rust compactor can finish building the HNSW
segment of the unified index, then validate filtered queries.

State before running: corrupt segment folder evicted, HNSW max_seq_id row
deleted -> compactor replays all 17104 records from sqlite into a fresh
HNSW index. It only makes progress while this process is alive.
"""
from __future__ import annotations

import time
from pathlib import Path

import chromadb
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
IDX = ROOT / "data" / "rag" / "indexes" / "unified"
COLLECTION = "unified_eeb23158c0ce"
SEG = IDX / "2d3dd64f-eb10-44a2-8d3c-0c8b5f45e673"

client = chromadb.PersistentClient(path=str(IDX))
col = client.get_collection(COLLECTION)
print(f"count() = {col.count()}")

# Grab a probe vector from sqlite-backed read (get may fail until HNSW is up,
# so use peek/first doc via query-free path: get by id of any known id).
# Fall back to an embedding-free probe once the index works.
t0 = time.time()
last_size = None
while time.time() - t0 < 1500:  # up to 25 min
    try:
        got = col.get(limit=1, include=["embeddings"])
        qvec = np.array(got["embeddings"][0], dtype=np.float32)
        r = col.query(query_embeddings=[qvec], n_results=3,
                      where={"theme": "ciberseguranca"})
        print(f"[+{time.time()-t0:6.0f}s] where-query OK: {r['ids'][0]}")
        for i, (cid, dist, meta) in enumerate(zip(r["ids"][0], r["distances"][0], r["metadatas"][0])):
            print(f"  {i+1}. {cid}  dist={dist:.4f}  theme={meta.get('theme')}")
        # Also a second theme to be safe
        r2 = col.query(query_embeddings=[qvec], n_results=3, where={"theme": "animais"})
        print(f"  animais: {r2['ids'][0]}")
        break
    except Exception as e:  # noqa: BLE001
        sizes = {f.name: f.stat().st_size for f in SEG.iterdir() if f.is_file()} if SEG.exists() else {}
        if sizes != last_size:
            print(f"[+{time.time()-t0:6.0f}s] still not ready ({type(e).__name__}); segment files: "
                  + " ".join(f"{k}={v}" for k, v in sorted(sizes.items())))
            last_size = dict(sizes)
        time.sleep(10)

else:
    raise SystemExit("compactor did not finish within the window")

# Confirm the index is durable: verify on-disk segment files look complete
if SEG.exists():
    print("\n=== on-disk segment files ===")
    for f in sorted(SEG.iterdir()):
        print(f"{f.name:22s} {f.stat().st_size:>14,} bytes")
try:
    client.close()
except AttributeError:
    pass
print(f"\nDone in {time.time()-t0:.0f}s")
