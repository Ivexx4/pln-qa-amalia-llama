"""Acrescenta os 11 livros de segurança/crifologia (PDFs locais) ao corpus cibersegurança.

Cada livro entra como um documento `livro_<chave>` no
data/rag/ciberseguranca/corpus.jsonl (texto extraído por pypdf, limitado a
MAX_CHARS por livro), de forma idempotente: uma nova execução substitui a
versão anterior com a mesma chave. No final, regenera o corpus unificado
(data/rag/corpus-unificado.jsonl) que o rebuild vetorial consome.

Uso: .\\.venv\\Scripts\\python.exe -I scripts\\add_livros_ciberseguranca.py
Depois, reconstruir o índice com scripts\\rebuild_unified_clean.py.
"""
from __future__ import annotations

import csv
import json
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import pypdf  # noqa: E402

from qa_pipeline import rag_corpus  # noqa: E402

STORAGE = Path(r"C:\Users\ivoro\OneDrive\Documentos\LIVROS E ARTIGOS IA\storage")
MAX_CHARS = 150_000  # tecto por livro para manter o índice dimensionado
MIN_CHARS = 5_000    # extração pequena demais: provável livro escaneado sem OCR

# (chave da referência, título para o cabeçalho dos excertos, caminho relativo do PDF)
BOOKS: list[tuple[str, str, str]] = [
    ("eilam_reversing_2005",
     "Eilam — Reversing: The Secrets of Reverse Engineering (2005)",
     r"4HZADWMW\2005 - Eilam - Reversing secrets of reverse engineering.pdf"),
    ("mourani_securing_2001",
     "Mourani — Securing & Optimizing Linux (2001)",
     r"EN2Z2B4I\2001 - Mourani - Securing & optimizing Linux the ultimate solution.pdf"),
    ("viega_network_2009",
     "Viega et al. — Network Security with OpenSSL (2009)",
     r"3EY7RM4X\2009 - Viega et al. - Network Security with OpenSSL Cryptography for Secure Communications.pdf"),
    ("lockhart_network_2004",
     "Lockhart — Network Security Hacks (2004)",
     r"IT3XR3V5\2004 - Lockhart - Network security hacks.pdf"),
    ("mcnab_network_2009",
     "McNab — Network Security Assessment (2009)",
     r"6JIEZILM\2009 - McNab - Network Security Assessment Know Your Network.pdf"),
    ("lowe_networking_2018",
     "Lowe — Networking All-In-One For Dummies (2018)",
     r"ZVH2SWP4\2018 - Lowe - Networking all-in-one for dummies.pdf"),
    ("barrett_linux_2007",
     "Barrett et al. — Linux Security Cookbook (2007)",
     r"HC8SIK9E\2007 - Barrett et al. - Linux Security Cookbook.pdf"),
    ("cachin_introduction_2011",
     "Cachin et al. — Introduction to Reliable and Secure Distributed Programming (2011)",
     r"33DQVT7G\2011 - Cachin et al. - Introduction to Reliable and Secure Distributed Programming.pdf"),
    ("stallings_cryptography_2017",
     "Stallings — Cryptography and Network Security (2017)",
     r"EIWI33IZ\2017 - Stallings - Cryptography and network security principles and practice.pdf"),
    ("menezes_handbook_1997",
     "Menezes et al. — Handbook of Applied Cryptography (1997)",
     r"7BV2PRRE\1997 - Menezes et al. - Handbook of applied cryptography.pdf"),
    ("chen_attacks_2024",
     "Chen et al. — Attacks, Defenses and Testing for Deep Learning (2024)",
     r"B583AGNF\2024 - Chen et al. - Attacks, Defenses and Testing for Deep Learning.pdf"),
]


def extract_pdf_text(path: Path) -> str:
    reader = pypdf.PdfReader(path)
    parts = [(page.extract_text() or "").strip() for page in reader.pages]
    text = "\n\n".join(p for p in parts if p)
    if len(text) > MAX_CHARS:
        cut = text.rfind("\n", 0, MAX_CHARS)
        text = text[:cut if cut > 0 else MAX_CHARS]
    return text


def write_corpus(corpus_path: Path, docs: list[dict]) -> None:
    with corpus_path.open("w", encoding="utf-8") as stream:
        for doc in docs:
            stream.write(json.dumps(doc, ensure_ascii=False) + "\n")


def main() -> None:
    theme_dir = rag_corpus.theme_dir("Cibersegurança")
    corpus_path = theme_dir / "corpus.jsonl"
    existing = [json.loads(line) for line in corpus_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    book_keys = {f"livro_{key}" for key, _, _ in BOOKS}
    base_docs = [d for d in existing if d["doc_id"] not in book_keys]
    # Resumível: livros já processados numa execução anterior ficam fora de base_docs,
    # e a extração só corre para os que ainda não têm doc `livro_<chave>` no corpus.
    processed = {d["doc_id"] for d in existing if d["doc_id"] in book_keys}
    total_chars = 0
    n_added = 0

    for key, title, rel in BOOKS:
        if f"livro_{key}" in processed:
            print(f"[{key}] já no corpus — a saltar.", flush=True)
            continue
        pdf = STORAGE / rel
        if not pdf.is_file():
            raise SystemExit(f"PDF inexistente: {pdf}")
        print(f"[{key}] a extrair {pdf.name} ...", flush=True)
        text = extract_pdf_text(pdf)
        if len(text) < MIN_CHARS:
            print(f"[{key}] AVISO: só {len(text)} caracteres extraíveis "
                  f"(livro escaneado sem OCR?) — excluído do corpus.", flush=True)
            continue
        doc = {"title": title, "url": "", "revision": "", "text": text,
               "doc_id": f"livro_{key}", "theme": "ciberseguranca",
               "retrieved": date.today().isoformat(), "origin": "livro"}
        base_docs.append(doc)
        total_chars += len(text)
        n_added += 1
        # Persistir de imediato para que uma execução interrompida seja retomável.
        write_corpus(corpus_path, base_docs)
        print(f"[{key}] {len(text):,} caracteres — guardado ({n_added} nesta execução).", flush=True)

    # fontes.csv: regenerado a partir do corpus (mesma estrutura/codec de build_corpus)
    with (theme_dir / "fontes.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["doc_id", "titulo", "url", "revisao", "recolhido_em", "caracteres", "origem"])
        for doc in base_docs:
            writer.writerow([doc["doc_id"], doc["title"], doc.get("url", ""), doc.get("revision", ""),
                             doc.get("retrieved", ""), len(doc["text"]), doc.get("origin", "semente")])

    out = rag_corpus.build_unified_corpus()
    print(f"\n{n_added} livros adicionados nesta execução; {len(base_docs)} documentos no tema.")
    print(f"Corpus unificado: {out}")
    print(f"Estimativa de excertos adicionados: ~{total_chars // 350} (500/150) e ~{total_chars // 750} (900/150).")


if __name__ == "__main__":
    main()
