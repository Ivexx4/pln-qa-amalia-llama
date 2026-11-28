"""Rebuild the persistent HNSW segment of the unified index from the sqlite log.

Precondition (done once, manually): the corrupt segment folder
``2d3dd64f-…/`` was moved aside and its ``max_seq_id`` row deleted, so the
segment re-subscribes from seq -1 and replays all 17 104 records.

This script must run to completion in a single long-lived process:
1. opens the collection -> triggers the full replay into a fresh HNSW index;
2. polls the segment until it has all vectors;
3. forces a final ``_persist()`` so ``index_metadata.pickle`` + the binary
   files are complete on disk before the process exits;
4. validates a where-filtered query for theme "ciberseguranca".
"""
from __future__ import annotations

import time
from pathlib import Path

import chromadb
from chromadb.segment.impl.manager.local import LocalSegmentManager
from chromadb.segment.impl.vector.local_persistent_hnsw import PersistentLocalHnswSegment

ROOT = Path(__file__).resolve().parent.parent
IDX = ROOT / "data" / "rag" / "indexes" / "unified"
COLLECTION = "unified_eeb23158c0ce"
EXPECTED = 17104

t0 = time.time()
client = chromadb.PersistentClient(path=str(IDX))
col = client.get_collection(COLLECTION)
print(f"[+{time.time()-t0:6.1f}s] collection opened; count() = {col.count()}")

manager = client._system.instance(LocalSegmentManager)
seg: PersistentLocalHnswSegment | None = None
for inst in manager._instances.values():
    if isinstance(inst, PersistentLocalHnswSegment):
        seg = inst
        break
assert seg is not None, "HNSW segment instance not found"
print(f"segment uuid: {seg._id}")

# Wait for the replay to finish (count() waits for consumer catch-up on the
# sqlite log, but the in-segment mapping lags slightly; poll both).
deadline = time.time() + 1800
while time.time() < deadline:
    mapped = len(seg._id_to_label)
    total = seg._total_elements_added
    print(f"[+{time.time()-t0:6.1f}s] mapped={mapped} total_added={total} pending_batch={seg._curr_batch.add_count}")
    if mapped + seg._curr_batch.add_count >= EXPECTED:
        break
    time.sleep(5)

if len(seg._id_to_label) + seg._curr_batch.add_count < EXPECTED:
    raise SystemExit(f"Replay stalled: only {len(seg._id_to_label)+seg._curr_batch.add_count}/{EXPECTED} vectors")

print(f"[+{time.time()-t0:6.1f}s] replay complete; forcing final _persist()")
seg._persist()
print(f"[+{time.time()-t0:6.1f}s] persisted; pickle ids = {len(seg._id_to_label)}")

# Validate: count + a where-filtered query for the target theme.
n = col.count()
print(f"[+{time.time()-t0:6.1f}s] count() = {n}")

import numpy as np

probe = col.get(limit=1, include=["embeddings"])
qvec = np.array(probe["embeddings"][0], dtype=np.float32)

for theme in ("ciberseguranca", "animais"):
    try:
        r = col.query(query_embeddings=[qvec], n_results=3,
                      where={"theme": theme}, include=["metadatas", "distances"])
        print(f"FILTERED theme={theme!r}:")
        for i, (cid, dist, meta) in enumerate(zip(r["ids"][0], r["distances"][0], r["metadatas"][0])):
            print(f"  {i+1}. {cid}  dist={dist:.4f}  meta_theme={meta.get('theme')}")
    except Exception as e:  # noqa: BLE001
        print(f"FILTERED theme={theme!r} FAILED: {type(e).__name__}: {e}")

# Confirm on-disk state is now complete.
seg_dir = IDX / str(seg._id)
print("\n=== on-disk state after rebuild ===")
for f in ("index_metadata.pickle", "data_level0.bin", "link_lists.bin", "header.bin"):
    p = seg_dir / f
    print(f"{f:22s} {p.stat().st_size:>12d} bytes" if p.exists() else f"{f:22s} <missing>")

try:
    client.close()
except AttributeError:
    pass
print(f"\nDone in {time.time()-t0:.1f}s")
