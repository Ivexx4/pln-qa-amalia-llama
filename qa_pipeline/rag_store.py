"""Bases de dados vetoriais: ChromaDB (persistente) e uma alternativa em memória (NumPy)."""
from __future__ import annotations

from pathlib import Path

import numpy as np


class MemoryStore:
    """Índice exato por similaridade do cosseno. Serve de alternativa sem dependências e para testes."""

    def __init__(self):
        self.ids: list[str] = []
        self.documents: list[str] = []
        self.metadatas: list[dict] = []
        self.matrix: np.ndarray | None = None

    def count(self) -> int:
        return len(self.ids)

    def add(self, ids, embeddings, documents, metadatas) -> None:
        vectors = np.asarray(embeddings, dtype=float)
        vectors = vectors / np.clip(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12, None)
        self.ids.extend(ids)
        self.documents.extend(documents)
        self.metadatas.extend(metadatas)
        self.matrix = vectors if self.matrix is None else np.vstack([self.matrix, vectors])

    def query(self, embedding, k: int) -> list[dict]:
        if self.matrix is None:
            return []
        vector = np.asarray(embedding, dtype=float)
        vector = vector / max(np.linalg.norm(vector), 1e-12)
        scores = self.matrix @ vector
        order = np.argsort(-scores, kind="stable")[:k]
        return [{"chunk_id": self.ids[i], "text": self.documents[i], "score": float(scores[i]),
                 **self.metadatas[i]} for i in order]


class ChromaStore:
    """Base de dados vetorial ChromaDB com índice HNSW (distância do cosseno), guardada em disco."""

    def __init__(self, path: Path, collection: str):
        try:
            import chromadb
        except ModuleNotFoundError as exc:
            raise ModuleNotFoundError(
                "chromadb é necessário para a base de dados vetorial; instalar com "
                "'python -m pip install -r requirements.txt' ou usar --store memory."
            ) from exc
        Path(path).mkdir(parents=True, exist_ok=True)
        self.client = chromadb.PersistentClient(path=str(path))
        self.collection = self.client.get_or_create_collection(name=collection,
                                                               metadata={"hnsw:space": "cosine"})
        self._embed_dim: int | None = None

    def count(self) -> int:
        return self.collection.count()

    def add(self, ids, embeddings, documents, metadatas) -> None:
        batch = 500
        if embeddings and isinstance(embeddings[0], (list, tuple)):
            self._embed_dim = len(embeddings[0])
        for start in range(0, len(ids), batch):
            end = start + batch
            self.collection.add(ids=list(ids[start:end]), embeddings=[list(map(float, e)) for e in embeddings[start:end]],
                                documents=list(documents[start:end]), metadatas=list(metadatas[start:end]))

    def query(self, embedding, k: int, where: dict | None = None) -> list[dict]:
        kwargs = {"query_embeddings": [list(map(float, embedding))], "n_results": k,
                  "include": ["documents", "metadatas", "distances"]}
        if where:
            kwargs["where"] = where
        result = self.collection.query(**kwargs)
        hits = []
        for chunk_id, text, meta, distance in zip(result["ids"][0], result["documents"][0],
                                                  result["metadatas"][0], result["distances"][0]):
            hits.append({"chunk_id": chunk_id, "text": text, "score": 1.0 - float(distance), **meta})
        return hits

    def wait_ready(self, timeout: float = 1800.0, interval: float = 5.0, verbose: bool = False) -> bool:
        """Aguarda o segmento HNSW ficar utilizável num processo persistente.

        O Chroma 1.5+ materializa o índice HNSW de forma assíncrona (compactor em
        Rust); logo após um ``add`` em massa, queries podem falhar com
        "Error finding id" até a reprodução sqlite->HNSW terminar. Esta sondagem mantém
        o processo vivo até o índice estabilizar (o compactor só progride enquanto o
        cliente está aberto). Devolve True quando pronto; False se o timeout expirar.
        """
        import time
        if self.count() == 0:
            return True  # sem excertos, não há HNSW a materializar
        dim = self._embed_dim
        probe = None
        if dim:
            probe = [0.0] * dim
        else:
            # Reabertura do índice: descobrir a dimensão por get (falla se o HNSW
            # ainda não está pronto; nesse caso usamos a dimensão conhecida).
            try:
                got = self.collection.get(limit=1, include=["embeddings"])
                if got["embeddings"]:
                    probe = list(got["embeddings"][0])
            except Exception:  # noqa: BLE001
                probe = None
        if probe is None:
            probe = [0.0] * 1024  # dimensão padrão dos embeddings bge-m3
        deadline = time.time() + timeout
        last_err = ""
        while time.time() < deadline:
            try:
                self.collection.query(query_embeddings=[probe], n_results=1,
                                      include=["metadatas"])
                if verbose:
                    print("Índice HNSW pronto.")
                return True
            except Exception as exc:  # noqa: BLE001
                last_err = f"{type(exc).__name__}: {str(exc)[:120]}"
                if verbose and last_err != getattr(self, "_wait_last_err", ""):
                    print(f"  a aguardar o índice HNSW ({last_err}) ...")
                    self._wait_last_err = last_err
                time.sleep(interval)
        if verbose:
            print(f"Timeout na preparação do índice HNSW: {last_err}")
        return False


def chunk_metadata(chunk: dict) -> dict:
    meta = {key: chunk.get(key) for key in ("doc_id", "title", "section", "url")}
    if "theme" in chunk:
        meta["theme"] = chunk["theme"]
    return meta


def build_index(store, chunks: list[dict], embeddings: list[list[float]], *, per_theme: bool = True) -> None:
    """Preenche um índice vazio; recusa índices já preenchidos com outro número de excertos.

    Quando ``per_theme`` é False, usa um ID composto (tema/doc_id) para evitar colisão em corpora unificados.
    """
    if len(chunks) != len(embeddings):
        raise ValueError("Número de excertos e de embeddings diferente.")
    if store.count():
        if store.count() != len(chunks):
            raise ValueError(f"O índice existente tem {store.count()} excertos e o corpus tem {len(chunks)}; "
                             "apague a pasta do índice ou altere o corpus/parâmetros.")
        return

    ids = []
    metas: list[dict] = []
    texts: list[str] = []
    for c in chunks:
        chunk_meta = chunk_metadata(c)
        if not per_theme and "theme" in c:
            ids.append(f"{c['theme']}__{c['chunk_id']}")
        else:
            ids.append(c["chunk_id"])
        metas.append(chunk_meta)
        texts.append(c["text"])
    store.add(ids, embeddings, texts, metas)
