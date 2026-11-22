"""Índices documentais persistentes e recuperação densa, lexical e híbrida."""
from __future__ import annotations

import re
import time
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from . import cache, llm
from .corpus import fingerprint, load_corpus, read_json, save_json

EMBEDDING_MODEL = "bge-m3:latest"


def is_wikipedia(provenance):
    host = urlsplit(provenance["location"]).hostname or ""
    return host == "wikipedia.org" or host.endswith(".wikipedia.org")


def chunk_documents(documents, size=256, overlap=32, sources="all"):
    if size < 1 or not 0 <= overlap < size or sources not in {"all", "wikipedia"}:
        raise ValueError("Segmentação inválida: 0 <= overlap < size; sources=all|wikipedia.")
    chunks = []
    for doc in sorted(documents, key=lambda item: item["id"]):
        provenance = [p for p in doc["provenance"] if sources == "all" or is_wikipedia(p)]
        if not provenance:
            continue
        for section_index, section in enumerate(doc["sections"]):
            words = list(re.finditer(r"\S+", section["text"]))
            for start in range(0, len(words), size - overlap):
                end = min(start + size, len(words))
                left, right = words[start].start(), words[end - 1].end()
                text = section["text"][left:right]
                identity = {"document": doc["id"], "section": section_index, "start": left, "end": right}
                chunks.append({"id": fingerprint(identity), **identity, "text": text,
                               "title": doc["title"], "page": section["page"], "label": section["section"],
                               "provenance": provenance})
                if end == len(words):
                    break
    return sorted(chunks, key=lambda item: item["id"])


def chroma_collection(path):
    import chromadb
    from chromadb.config import Settings
    client = chromadb.PersistentClient(path=str(Path(path) / "chroma"), settings=Settings(anonymized_telemetry=False))
    collection = client.get_or_create_collection("documents", metadata={"hnsw:space": "cosine"}, embedding_function=None)
    return client, collection


def build_index(corpus_path, root, size=256, overlap=32, sources="all", model=EMBEDDING_MODEL,
                *, store=None, control=None, embed_fn=None):
    corpus = load_corpus(corpus_path)
    digest = llm.model_digests([model])[model]
    print(
        f"[ÍNDICE] A preparar chunks | modelo={model} | "
        f"chunk_words={size} | overlap={overlap} | fontes={sources}",
        flush=True
    )
    chunk_started = time.perf_counter()
    chunks = chunk_documents(corpus["documents"], size, overlap, sources)
    print(
        f"[ÍNDICE] Segmentação concluída: {len(chunks)} chunks "
        f"em {time.perf_counter() - chunk_started:.1f}s.",
        flush=True
    )
    if not chunks:
        raise ValueError("Não existem excertos para indexar.")
    manifest = {"version": 1, "corpus_sha256": corpus["sha256"], "embedding_model": model,
                "embedding_digest": digest, "chunk_words": size, "overlap_words": overlap,
                "sources": sources, "chunks_sha256": fingerprint(chunks),
                "code_sha256": cache.digest_file(Path(__file__))}
    index_id = fingerprint(manifest)
    out = Path(root) / index_id
    cache.ensure_manifest(out, manifest)
    if (out / "index.json").exists():
        print(f"[ÍNDICE] Índice já existente; a validar: {out}", flush=True)
        load_index_manifest(out)
        print("[ÍNDICE] Índice existente válido; não é necessário recalcular embeddings.", flush=True)
        return out
    save_json(out / "chunks.json", chunks)
    vector_path = out / "vectors.jsonl"
    vectors = cache.read_cache(vector_path, store)
    client, collection = chroma_collection(out)
    batch_size = 32
    total_batches = (len(chunks) + batch_size - 1) // batch_size
    index_started = time.perf_counter()
    print(
        f"[EMBEDDINGS] A indexar {len(chunks)} chunks em {total_batches} lotes "
        f"de até {batch_size} | modelo={model}",
        flush=True
    )
    for batch_number, offset in enumerate(range(0, len(chunks), batch_size), start=1):
        if control:
            control()
        batch = chunks[offset:offset + batch_size]
        missing = [chunk for chunk in batch if chunk["id"] not in vectors]
        print(
            f"[EMBEDDINGS] Lote {batch_number}/{total_batches} | "
            f"chunks={len(batch)} | embeddings em falta={len(missing)}",
            flush=True
        )
        if missing:
            embedding_started = time.perf_counter()
            embeddings = (embed_fn or llm.embed)([chunk["text"] for chunk in missing], model)
            for chunk, vector in zip(missing, embeddings, strict=True):
                item = {"id": chunk["id"], "vector": vector}
                cache.append_cache(vector_path, item, store)
                vectors[item["id"]] = item
            print(
                f"[EMBEDDINGS] Lote {batch_number}/{total_batches} calculado "
                f"em {time.perf_counter() - embedding_started:.1f}s.",
                flush=True
            )
        else:
            print(f"[EMBEDDINGS] Lote {batch_number}/{total_batches}: embeddings recuperados da cache.", flush=True)
        collection.upsert(ids=[chunk["id"] for chunk in batch],
                          embeddings=[vectors[chunk["id"]]["vector"] for chunk in batch],
                          documents=[chunk["text"] for chunk in batch])
        print(
            f"[EMBEDDINGS] Progresso: {min(offset + len(batch), len(chunks))}/{len(chunks)} "
            f"chunks ({batch_number}/{total_batches} lotes).",
            flush=True
        )
    if collection.count() != len(chunks):
        raise ValueError("Número inesperado de vetores; índice incompleto.")
    print(
        f"[ÍNDICE] Todos os {len(chunks)} vetores confirmados na coleção "
        f"({time.perf_counter() - index_started:.1f}s).",
        flush=True
    )
    if store is not None:
        cache.export_cache(vector_path, store)
    manifest = {**manifest, "id": index_id, "count": len(chunks), "complete": True,
                "vectors_sha256": cache.digest_file(vector_path)}
    save_json(out / "index.json", manifest)
    print(f"[ÍNDICE OK] Índice completo e guardado em: {out}", flush=True)
    return out


def load_index_manifest(path):
    path = Path(path)
    manifest = read_json(path / "index.json")
    build = read_json(path / "manifest.json")
    if (not manifest.get("complete") or manifest.get("id") != fingerprint(build)
            or any(manifest.get(key) != value for key, value in build.items())
            or manifest["chunks_sha256"] != fingerprint(read_json(path / "chunks.json"))
            or manifest["vectors_sha256"] != cache.digest_file(path / "vectors.jsonl")):
        raise ValueError("Índice incompleto, incompatível ou alterado.")
    return manifest


class ExternalRetriever:
    def __init__(self, path, top_k=3, method="dense", *, embed_fn=None):
        self.embed_fn = embed_fn or llm.embed
        if method not in {"dense", "tfidf", "hybrid"} or top_k < 1:
            raise ValueError("Método ou top-k inválido.")
        self.path, self.top_k, self.method = Path(path), top_k, method
        self.manifest = load_index_manifest(self.path)
        self.chunks = read_json(self.path / "chunks.json")
        self.by_id = {item["id"]: item for item in self.chunks}
        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), lowercase=True)
        self.lexical = self.vectorizer.fit_transform([chunk["text"] for chunk in self.chunks])
        self.client = self.collection = None
        self.checked_digest = False

    def _dense(self, question):
        model = self.manifest["embedding_model"]
        if not self.checked_digest:
            if llm.model_digests([model])[model] != self.manifest["embedding_digest"]:
                raise ValueError("O modelo de embeddings mudou; criar novo índice.")
            self.checked_digest = True
        path = self.path / "queries" / (cache.digest_text(question) + ".json")
        if path.exists():
            item = read_json(path)
            if (item["question"] != question or item["index"] != self.manifest["id"]
                    or item.get("vector_sha256") != fingerprint(item["vector"])):
                raise ValueError("Cache de embedding incompatível.")
            vector = item["vector"]
        else:
            vector = self.embed_fn([question], model)[0]
            save_json(path, {"question": question, "index": self.manifest["id"], "vector": vector,
                             "vector_sha256": fingerprint(vector)})
        if self.collection is None:
            self.client, self.collection = chroma_collection(self.path)
            stored = self.collection.get(include=["embeddings"])
            expected = cache.read_cache(self.path / "vectors.jsonl")
            if set(stored["ids"]) != set(self.by_id):
                raise ValueError("A base vetorial não corresponde ao índice congelado.")
            for identifier, embedding in zip(stored["ids"], stored["embeddings"], strict=True):
                if not np.allclose(embedding, expected[identifier]["vector"], atol=1e-6):
                    raise ValueError("Vetor persistente alterado.")
        result = self.collection.query(query_embeddings=[vector], n_results=len(self.chunks), include=["distances"])
        scores = [(identifier, 1.0 - distance) for identifier, distance in
                  zip(result["ids"][0], result["distances"][0], strict=True)]
        return sorted(scores, key=lambda pair: (-pair[1], pair[0]))

    def _tfidf(self, question):
        scores = (self.lexical @ self.vectorizer.transform([question]).T).toarray().ravel()
        return sorted([(chunk["id"], float(score)) for chunk, score in zip(self.chunks, scores, strict=True)
                       if score > 0], key=lambda pair: (-pair[1], pair[0]))

    def retrieve(self, question, top_k=None):
        started = time.perf_counter()
        k = self.top_k if top_k is None else top_k
        if k < 1:
            raise ValueError("top-k deve ser positivo.")
        identity = {"question": question, "index": self.manifest["id"], "method": self.method,
                    "top_k": k, "rrf": 60, "candidates": 20, "code": cache.digest_file(Path(__file__))}
        path = self.path / "retrieval" / (fingerprint(identity) + ".json")
        if path.exists():
            record = read_json(path)
            if record["identity"] != identity or record.get("hits_sha256") != fingerprint(record["hits"]):
                raise ValueError("Cache de recuperação incompatível.")
            return record["hits"], time.perf_counter() - started, True
        if self.method == "dense":
            ranked = self._dense(question)
        elif self.method == "tfidf":
            ranked = self._tfidf(question)
        else:
            scores = {}
            for ranking in (self._dense(question)[:20], self._tfidf(question)[:20]):
                for rank, (identifier, _) in enumerate(ranking, 1):
                    scores[identifier] = scores.get(identifier, 0.0) + 1.0 / (60 + rank)
            ranked = sorted(scores.items(), key=lambda pair: (-pair[1], pair[0]))
        hits = [{**self.by_id[identifier], "score": float(score), "rank": rank}
                for rank, (identifier, score) in enumerate(ranked[:k], 1)]
        elapsed = time.perf_counter() - started
        save_json(path, {"identity": identity, "hits": hits, "hits_sha256": fingerprint(hits), "seconds": elapsed})
        return hits, elapsed, False
