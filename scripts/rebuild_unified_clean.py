"""Reconstrói o índice ChromaDB unificado num único processo de longa duração.

Re-embute os excertos de todos os temas via Ollama (bge-m3) e cria as duas
coleções do varrimento (chunk_chars=500 e 900; top_k e theme só afetam a
recuperação, partilham o índice). Valida as queries filtradas
where={"theme": ...} antes de fechar.

Executar com a pasta do índice limpa e SEM outro processo a abri-la em
paralelo (o compactor Rust do Chroma 1.5 só materializa o HNSW enquanto um
cliente está vivo; processos concorrentes corrompem-no).
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import chromadb  # noqa: E402

from qa_pipeline import cache, rag_config, rag_corpus, rag_embed, rag_store  # noqa: E402


def collection_name(chunk_chars: int) -> str:
    params = {"embed_model": rag_config.DEFAULT_EMBED_MODEL,
              "chunk_chars": chunk_chars,
              "chunk_overlap": rag_config.CHUNK_OVERLAP_CHARS}
    return f"unified_{cache.digest_text(json.dumps(params, sort_keys=True))[:12]}"


def prepare_chunks(chunk_chars: int) -> list[dict]:
    """Mesma preparação que build_unified_store (rag_cli.py)."""
    docs = rag_corpus.load_unified_corpus()
    for doc in docs:
        if "theme" in doc and not doc["doc_id"].startswith(f"{rag_corpus.slugify(doc['theme'])}__"):
            doc["doc_id"] = f"{rag_corpus.slugify(doc['theme'])}__{doc['doc_id']}"
    theme_of = {d["doc_id"]: d.get("theme") for d in docs if "theme" in d}
    chunks = rag_corpus.chunk_corpus(docs, size=chunk_chars, overlap=rag_config.CHUNK_OVERLAP_CHARS)
    for c in chunks:
        theme = theme_of.get(c.get("doc_id", ""))
        if theme is not None:
            c["theme"] = theme
    return chunks


def build_one(client, chunk_chars: int) -> None:
    name = collection_name(chunk_chars)
    chunks = prepare_chunks(chunk_chars)
    expected = len(chunks)
    # Guarda de re-entrada: se uma execução anterior morreu a meio do embutir,
    # resta um índice parcial; apaga-o e reconstrói do zero.
    existing = 0
    try:
        existing = client.get_collection(name).count()
    except Exception:  # noqa: BLE001
        # Coleção corrompida - apagar
        try:
            client.delete_collection(name)
        except Exception:
            pass
        existing = 0
    if existing:
        if existing == expected:
            print(f"[{name}] já tem {existing} excertos — embutir ignorado.", flush=True)
            # Mesmo assim, criar store e validar
            store = rag_store.ChromaStore(rag_config.RAG_DIR / "indexes" / "unified", name)
            if not store.wait_ready(timeout=1800, interval=10, verbose=True):
                raise SystemExit(f"[{name}] o HNSW não estabilizou na janela de 30 min")
            return
        else:
            print(f"[{name}] índice parcial com {existing} excertos (esperados {expected}) — "
                  f"a apagar e reconstruir.", flush=True)
            try:
                client.delete_collection(name)
            except Exception:
                pass
            existing = 0

    store = rag_store.ChromaStore(rag_config.RAG_DIR / "indexes" / "unified", name)
    if not existing:
        t0 = time.time()
        print(f"[{name}] {expected} excertos — a embutir com {rag_config.DEFAULT_EMBED_MODEL} "
              f"(batch 128) ...", flush=True)
        vectors = rag_embed.embed_all(rag_config.DEFAULT_EMBED_MODEL, [c["text"] for c in chunks],
                                      batch_size=128)
        rag_store.build_index(store, chunks, vectors, per_theme=False)
        print(f"[{name}] embutir feito em {(time.time() - t0) / 60:.1f} min", flush=True)
    # Aguardar materialização do HNSW - CRÍTICO: manter cliente vivo
    if not store.wait_ready(timeout=1800, interval=5, verbose=True):
        raise SystemExit(f"[{name}] o HNSW não estabilizou na janela de 30 min")
    # Verificar count APÓS wait_ready (compactor já materializou)
    print(f"[{name}] count() = {store.count()}", flush=True)
    got = store.collection.get(limit=1, include=["embeddings"])
    v = got["embeddings"][0]
    for theme in ("ciberseguranca", "animais"):
        r = store.collection.query(query_embeddings=[v], n_results=3, where={"theme": theme},
                                   include=["metadatas", "distances"])
        assert r["ids"][0], f"[{name}] sem hits para theme={theme}"
        print(f"[{name}] where theme={theme!r} -> {len(r['ids'][0])} hits; topo: {r['ids'][0][0]}",
              flush=True)


def main() -> None:
    client = chromadb.PersistentClient(path=str(rag_config.RAG_DIR / "indexes" / "unified"))
    print("Cliente aberto; a construir as duas coleções em sequência ...", flush=True)
    build_one(client, 500)
    # Wait for compactor to fully materialize first collection's HNSW
    print("[main] aguardando 30s para compactor materializar HNSW da primeira coleção...", flush=True)
    time.sleep(30)
    build_one(client, 900)
    name = collection_name(900)
    col = client.get_collection(name)
    got = col.get(limit=1, include=["embeddings"])
    r = col.query(query_embeddings=[got["embeddings"][0]], n_results=3,
                  where={"theme": "ciberseguranca"}, include=["metadatas", "distances"])
    print(f"\n=== top-3 'ciberseguranca' ({name}) ===")
    for i, (cid, dist, meta) in enumerate(zip(r["ids"][0], r["distances"][0], r["metadatas"][0])):
        print(f"  {i + 1}. {cid}  dist={dist:.4f}  url={meta.get('url', '')[:80]}")
    # Keep client open a bit more for compactor to finish second collection
    print("[main] aguardando 15s para compactor finalizar...", flush=True)
    time.sleep(15)
    client.close()
    print("\nConstrução concluída; cliente fechado. Fazer verificação cross-processo a seguir.")


if __name__ == "__main__":
    main()
