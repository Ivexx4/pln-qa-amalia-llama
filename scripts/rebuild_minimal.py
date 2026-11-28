import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import json
import time
import chromadb
from qa_pipeline import rag_config, rag_corpus, rag_embed, rag_store, cache

# Simplified rebuild: just do it once to ensure we don't hit the HNSW compactor bug again
def collection_name(chunk_chars: int) -> str:
    params = {"embed_model": rag_config.DEFAULT_EMBED_MODEL,
              "chunk_chars": chunk_chars,
              "chunk_overlap": rag_config.CHUNK_OVERLAP_CHARS}
    return f"unified_{cache.digest_text(json.dumps(params, sort_keys=True))[:12]}"

def main():
    client = chromadb.PersistentClient(path=str(rag_config.RAG_DIR / "indexes" / "unified"))

    # Try just one collection first (500 chars)
    chunk_chars = 500
    name = collection_name(chunk_chars)

    print(f"Building {name} ...")
    docs = rag_corpus.load_unified_corpus()
    for doc in docs:
        if "theme" in doc and not doc["doc_id"].startswith(f"{rag_corpus.slugify(doc['theme'])}__"):
            doc["doc_id"] = f"{rag_corpus.slugify(doc['theme'])}__{doc['doc_id']}"

    chunks = rag_corpus.chunk_corpus(docs, size=chunk_chars, overlap=rag_config.CHUNK_OVERLAP_CHARS)

    # Associate themes
    theme_of = {d["doc_id"]: d.get("theme") for d in docs if "theme" in d}
    for c in chunks:
        c["theme"] = theme_of.get(c.get("doc_id", ""), "Ciberseguranca")

    store = rag_store.ChromaStore(rag_config.RAG_DIR / "indexes" / "unified", name)
    vectors = rag_embed.embed_all(rag_config.DEFAULT_EMBED_MODEL, [c["text"] for c in chunks], batch_size=64)
    rag_store.build_index(store, chunks, vectors, per_theme=False)

    print("Wait for HNSW...")
    store.wait_ready(timeout=1800, interval=10, verbose=True)
    print(f"Collection {name} ready. Count: {store.count()}")

    client.close()

if __name__ == '__main__':
    main()
