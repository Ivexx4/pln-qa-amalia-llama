"""Recuperação de documentos externos e montagem limitada do contexto RAG."""
from __future__ import annotations

from typing import Sequence

from .rag_index import ExternalRetriever


def build_retriever(index_path, top_k: int = 3, method="dense"):
    """Só aceita um índice documental persistente, nunca um dataframe QA."""
    if index_path is None or hasattr(index_path, "columns"):
        raise ValueError("O RAG exige um índice documental externo (--rag-index).")
    return ExternalRetriever(index_path, top_k, method)


def retrieve_context(question: str, retriever, top_k: int | None = None):
    return retriever.retrieve(question, top_k)[0]


def pack_context(context: Sequence[dict], max_chars=8000):
    """Conta cabeçalhos e separadores; só o último excerto pode ser cortado."""
    if max_chars < 1:
        raise ValueError("O orçamento de contexto deve ser positivo.")
    blocks, used = [], []
    length = 0
    for item in context:
        title = item['title'].replace('\n', ' ')[:200]
        header = f"[Excerto {len(used) + 1}: {title}; {item['label']}]\n"
        separator = "\n\n" if blocks else ""
        available = max_chars - length - len(separator) - len(header)
        if available <= 0:
            break
        text = item["text"][:available]
        block = separator + header + text
        blocks.append(block)
        length += len(block)
        used.append({**item, "sent_text": text, "truncated": len(text) < len(item["text"])})
        if used[-1]["truncated"]:
            break
    return "".join(blocks), used


def format_context(context: Sequence[dict]) -> str:
    """Formata apenas conteúdo proveniente de documentos externos."""
    return pack_context(context)[0]
