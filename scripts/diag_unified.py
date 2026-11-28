"""Diagnose the stuck persistent HNSW segment of the unified index.

Introspects: pickle id_to_label size, on-disk HNSW binary element count,
sqlite max_seq_id, and whether a where-filtered query succeeds.
"""
from __future__ import annotations

import os
import pickle
import sqlite3
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
IDX = ROOT / "data" / "rag" / "indexes" / "unified"
COLLECTION = "unified_eeb23158c0ce"

SEG = IDX / "2d3dd64f-eb10-44a2-8d3c-0c8b5f45e673"

print("=== on-disk HNSW binary ===")
for f in ("index_metadata.pickle", "data_level0.bin", "link_lists.bin", "header.bin", "length.bin"):
    p = SEG / f
    if p.exists():
        print(f"{f:22s} {p.stat().st_size:>10d} bytes")
    else:
        print(f"{f:22s} <missing>")

# pickle mapping size
pk = SEG / "index_metadata.pickle"
if pk.exists():
    with open(pk, "rb") as fh:
        pd_ = pickle.load(fh)
    print("pickle id_to_label :", len(pd_.id_to_label))
    print("pickle total_added :", pd_.total_elements_added)

# header.bin -> current count stored in HNSW
hdr = SEG / "header.bin"
if hdr.exists():
    with open(hdr, "rb") as fh:
        raw = fh.read(100)
    import struct
    # header.bin layout: int64 max_elements, int64 cur_elements, ...
    if len(raw) >= 16:
        max_el, cur_el = struct.unpack("<qq", raw[:16])
        print("header.bin       : max_elements=%d cur_elements=%d" % (max_el, cur_el))

print("\n=== sqlite max_seq_id ===")
con = sqlite3.connect(str(IDX / "chroma.sqlite3"))
for row in con.execute("select segment_id, seq_id from max_seq_id order by seq_id"):
    print(row)
print("vector records in sqlite (count of log entries for the collection):")
# The log is stored in a table; approximate by max_seq_id of the metadata segment.
print("doc rows:", list(con.execute("select count(*) from embeddings")))
con.close()

print("\n=== live chroma introspection + where query ===")
import chromadb
import numpy as np

client = chromadb.PersistentClient(path=str(IDX))
col = client.get_collection(COLLECTION, configuration={"hnsw:construction_ef": 100})
t0 = time.time()
n = col.count()
print(f"count() = {n}  ({time.time()-t0:.1f}s)")

# Grab a real embedding to reuse as the query vector
got = col.get(limit=1, include=["embeddings"])
if got["ids"]:
    qvec = np.array(got["embeddings"][0], dtype=np.float32)
    print("reused embedding for id:", got["ids"][0])
else:
    qvec = np.random.rand(1024).astype(np.float32)

# Unfiltered
r = col.query(query_embeddings=[qvec], n_results=3, include=["metadatas", "documents"])
print("UNFILTERED top-3 ids:", [i for i in r["ids"][0]])
print("  themes:", [m.get("theme") for m in r["metadatas"][0]])

# Filtered
try:
    rf = col.query(query_embeddings=[qvec], n_results=3,
                   where={"theme": "ciberseguranca"}, include=["metadatas", "documents"])
    print("FILTERED  top-3 ids:", [i for i in rf["ids"][0]])
    print("  themes:", [m.get("theme") for m in rf["metadatas"][0]])
    if rf["ids"][0]:
        print("DISTANCES:", [d for d in rf["distances"][0]])
except Exception as e:  # noqa: BLE001
    print("FILTERED  FAILED:", type(e).__name__, "-", e)
