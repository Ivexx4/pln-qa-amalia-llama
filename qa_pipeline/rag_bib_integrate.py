"""Integração das fontes de relatorio/rag.bib ao pipeline RAG corpus.

Fontes unificadas num único catálogo:
- @online (59):
  - URLs Wikipedia en: busca equivalente PT no search da Wikipédia lusófona
  - URLs não-Wikipedia: descarrega direto com Downloader + trafilatura/pypdf
- @book (11, PDFs locais): extração com pypdf (tecto 150k caracteres/livro),
  guardados no corpus.jsonl do tema como `livro_<chave>` (idempotente)
- Gera corpus.jsonl mixto (Wikipedia textos longos + web pages curtas + livros)
- Atualiza seeds.txt de cada tema com títulos PT encontrados
- Salva fontes.csv documentando origem (wiki vs web vs livro)
"""
from __future__ import annotations

import csv
import json
import re
import time
from datetime import date
from pathlib import Path
from urllib.parse import urlsplit

import pypdf
import requests

from qa_pipeline import cache, rag_config
from qa_pipeline.rag_corpus import slugify, theme_dir, fetch_article
from qa_pipeline.corpus import Downloader, extract_sections

# (chave da referência, título para o cabeçalho dos excertos, caminho relativo do PDF)
BOOK_PDFS: dict[str, tuple[str, str]] = {
    "eilam_reversing_2005": (
        "Eilam — Reversing: The Secrets of Reverse Engineering (2005)",
        r"4HZADWMW\2005 - Eilam - Reversing secrets of reverse engineering.pdf"),
    "mourani_securing_2001": (
        "Mourani — Securing & Optimizing Linux (2001)",
        r"EN2Z2B4I\2001 - Mourani - Securing & optimizing Linux the ultimate solution.pdf"),
    "viega_network_2009": (
        "Viega et al. — Network Security with OpenSSL (2009)",
        r"3EY7RM4X\2009 - Viega et al. - Network Security with OpenSSL Cryptography for Secure Communications.pdf"),
    "lockhart_network_2004": (
        "Lockhart — Network Security Hacks (2004)",
        r"IT3XR3V5\2004 - Lockhart - Network security hacks.pdf"),
    "mcnab_network_2009": (
        "McNab — Network Security Assessment (2009)",
        r"6JIEZILM\2009 - McNab - Network Security Assessment Know Your Network.pdf"),
    "lowe_networking_2018": (
        "Lowe — Networking All-In-One For Dummies (2018)",
        r"ZVH2SWP4\2018 - Lowe - Networking all-in-one for dummies.pdf"),
    "barrett_linux_2007": (
        "Barrett et al. — Linux Security Cookbook (2007)",
        r"HC8SIK9E\2007 - Barrett et al. - Linux Security Cookbook.pdf"),
    "cachin_introduction_2011": (
        "Cachin et al. — Introduction to Reliable and Secure Distributed Programming (2011)",
        r"33DQVT7G\2011 - Cachin et al. - Introduction to Reliable and Secure Distributed Programming.pdf"),
    "stallings_cryptography_2017": (
        "Stallings — Cryptography and Network Security (2017)",
        r"EIWI33IZ\2017 - Stallings - Cryptography and network security principles and practice.pdf"),
    "menezes_handbook_1997": (
        "Menezes et al. — Handbook of Applied Cryptography (1997)",
        r"7BV2PRRE\1997 - Menezes et al. - Handbook of applied cryptography.pdf"),
    "chen_attacks_2024": (
        "Chen et al. — Attacks, Defenses and Testing for Deep Learning (2024)",
        r"B583AGNF\2024 - Chen et al. - Attacks, Defenses and Testing for Deep Learning.pdf"),
}

# Base storage path for PDFs
BOOK_STORAGE = Path(r"C:\Users\ivoro\OneDrive\Documentos\LIVROS E ARTIGOS IA\storage")
MAX_BOOK_CHARS = 150_000
MIN_BOOK_CHARS = 5_000


def extract_book_text(key: str) -> str | None:
    """Extrai texto do PDF do livro via pypdf, com tecto de 150k chars.
    Retorna o texto ou None se o PDF não existir ou a extração falhar."""
    if key not in BOOK_PDFS:
        return None
    title, rel_path = BOOK_PDFS[key]
    pdf_path = BOOK_STORAGE / rel_path
    if not pdf_path.is_file():
        print(f"  [book] PDF inexistente: {pdf_path}")
        return None
    try:
        reader = pypdf.PdfReader(pdf_path)
        parts = [(page.extract_text() or "").strip() for page in reader.pages]
        text = "\n\n".join(p for p in parts if p)
        if len(text) > MAX_BOOK_CHARS:
            cut = text.rfind("\n", 0, MAX_BOOK_CHARS)
            text = text[:cut if cut > 0 else MAX_BOOK_CHARS]
        if len(text) < MIN_BOOK_CHARS:
            print(f"  [book] {key}: só {len(text)} chars extraíveis (livro escaneado sem OCR?) — excluído.")
            return None
        return text
    except Exception as e:
        print(f"  [book] Erro a extrair {key}: {type(e).__name__}: {e}")
        return None


def parse_rag_bib(path: Path) -> list[dict]:
    """Retorna lista de dicts: {key, type, title, url, urldate, author, year, publisher}.

    `@online` exige url; `@book` exige author+year+title e é marcado com type='book'
    (o caminho do PDF vem de BOOK_PDFS[key]).
    """
    text = path.read_text(encoding="utf-8")
    entries = []
    current = None
    attr_re = re.compile(r"((title|url|urldate|author|year|publisher|edition)\s*=\s*\{([^}]*)\})")
    for line in text.split("\n"):
        stripped = line.strip()
        m = re.match(r"@(\w+)\{([\w-]+),?\s*$", stripped)
        if m:
            etype, key = m.group(1), m.group(2)
            if etype not in ("online", "book"):
                continue
            current = {"key": key, "type": etype}
            for am in attr_re.finditer(stripped):
                current[am.group(2)] = am.group(3)
            continue
        if current is not None:
            for am in attr_re.finditer(stripped):
                current[am.group(2)] = am.group(3)
            if stripped == "}":
                if current["type"] == "online" and "url" in current:
                    entries.append(current)
                elif current["type"] == "book" and "author" in current and "year" in current:
                    entries.append(current)
                current = None
    return entries


# Mapeamento entry key prefix → tema (os nomes têm de coincidir com os do dataset,
# porque a recuperação unificada filtra por slugify(tema do dataset)).
KEY_THEME_PREFIX = [
    ("fonte-anatomia-", "Corpo Humano e Anatomia"),
    ("fonte-animais-", "Animais"),
    ("fonte-basket-", "Basquetebol"),
    ("fonte-cinema-", "Cinema"),
    ("fonte-f1-", "F1"),
    ("fonte-filosofia-", "Filosofia"),
    ("fonte-mitologia-", "Mitologia Grega"),
    ("fonte-cyber-", "Cibersegurança"),
    ("fonte-futebol-", "Futebol"),
    ("fonte-gastronomia-", "Gastronomia"),
    ("fonte-geografia-", "Geografia de Portugal"),
    ("fonte-brasil-", "Geografia do Brasil"),
    ("fonte-coimbra-", "Tradições Académicas de Coimbra"),
    ("fonte-festas-", "Tradições e festas"),
    ("fonte-historia-", "História de Portugal"),
    ("fonte-jogos-", "Videojogos"),
    ("fonte-motores-", "Motorizações e Energia Automóvel"),
    ("fonte-olimpicos-", "Jogos Olímpicos"),
    ("fonte-paises-", "Países"),
    ("fonte-pintura-", "Pintura"),
    ("fonte-portugal-", "Geografia de Portugal"),
    ("fonte-tenis-", "Ténis"),
    ("fonte-teologia-", "Teologia e Filosofia"),
    ("fonte-vinhos-", "Vinhos"),
]


def map_theme(key: str, entry_type: str | None = None) -> str | None:
    for prefix, theme in KEY_THEME_PREFIX:
        if key.startswith(prefix):
            return theme
    # Fallback: all @book entries are cybersecurity books
    if entry_type == "book":
        return "Ciberseguranca"
    return None


# Mapping manual para casos onde search automático falha
MANUAL_PTITLE = {
    "Animal": "Animalia",
    "Human body": "Corpo humano",
    "Basketball": "Basquetebol",
    "Cinema": "Cinema",
    "History of film": "História do cinema",
    "Tennis": "Ténis",
    "Philosophy": "Filosofia",
    "Computer security": "Segurança informática",
    "Cybersecurity": "Cibersegurança",
    "Body": "Corpo humano",
    "Coimbra": "Coimbra",
    "Hajj": "Hajj",
    "Gastronomy": "Gastronomia",
    "Internal combustion engine": "Motor de combustão interna",
    "Summer Olympic Games": "Jogos Olímpicos de Verão",
    "Vinification": "Vinificação",
}

# Correspondência curada: chave da referência en-wiki -> artigo da Wikipédia PT a materializar
# (o primeiro hit da pesquisa automática é errado para várias chaves; aqui fixa-se o artigo
# que realmente serve o tema). Usada para produzir o documento JSON 1:1 do rag.bib.
WIKI_PT_TITLE = {
    "fonte-anatomia-wiki": "Corpo humano",
    "fonte-animais-wiki": "Animal",
    "fonte-basket-wiki": "Basquetebol",
    "fonte-brasil-wiki": "Geografia do Brasil",
    "fonte-cinema-wiki": "História do cinema",
    "fonte-coimbra-wiki": "Queima das Fitas",
    "fonte-coimbra-wiki-coimbra": "Coimbra",
    "fonte-cyber-wiki": "Segurança da informação",
    "fonte-f1-wiki": "Fórmula 1",
    "fonte-festas-wiki": "Carnaval",
    "fonte-festas-wiki-hajj": "Hajj",
    "fonte-filosofia-wiki": "Filosofia",
    "fonte-futebol-wiki": "Futebol",
    "fonte-gastronomia-wiki": "Cozinha portuguesa",
    "fonte-gastronomia-wiki-gastronomia": "Gastronomia",
    "fonte-historia-wiki": "História de Portugal",
    "fonte-jogos-wiki": "Videojogos",
    "fonte-mitologia-wiki": "Mitologia grega",
    "fonte-motores-wiki": "Veículo híbrido",
    "fonte-motores-wiki-motor": "Motor de combustão interna",
    "fonte-olimpicos-wiki": "Jogos Olímpicos",
    "fonte-olimpicos-wiki-veio": "Jogos Olímpicos de Verão",
    "fonte-paises-wiki": "Lista de países",
    "fonte-pintura-wiki": "Pintura",
    "fonte-portugal-wiki": "Geografia de Portugal",
    "fonte-tenis-wiki": "Ténis",
    "fonte-teologia-wiki": "Tomás de Aquino",
    "fonte-vinhos-wiki": "Vinho",
    "fonte-vinhos-wiki-vinificacao": "Vinificação",
}


def _wiki_get(session: requests.Session, params: dict, retries: int = 3) -> dict:
    """GET à API da Wikipédia em português; retry em 429/5xx."""
    full = {**params, "format": "json", "formatversion": 2}
    for attempt in range(retries + 1):
        r = session.get(rag_config.WIKI_API, params=full, timeout=30)
        if r.status_code in {429} or r.status_code >= 500:
            wait = min(rag_config.WIKI_BACKOFF_SECONDS * 2 ** attempt, 60)
            if attempt == retries:
                break
            time.sleep(wait)
            continue
        r.raise_for_status()
        return r.json()
    raise ConnectionError(f"Wikipedia retornou erro após {retries} tentativas")


def search_pt_title(session: requests.Session, query: str, limit: int = 2) -> str | None:
    """Busca título equivalente em pt.wikipedia.org para um termo em inglês/português."""
    data = _wiki_get(session, {"action": "query", "list": "search", "srsearch": query,
                               "srlimit": limit, "srprop": ""})
    results = data.get("query", {}).get("search", [])
    return results[0]["title"] if results else None


def fetch_web_source(session: requests.Session, url: str) -> dict | None:
    """Baixa página HTML/PDF não-Wikipedia e extrai texto.
    Retorna dict com {title, url, text, source_type='web'} ou None."""
    try:
        downloader = Downloader(interval=1.0, timeout=30)
        content, content_type, location = downloader.fetch(url)
    except Exception as e:
        print(f"  Web fetch FAIL {url[:70]}: {type(e).__name__}: {e}")
        return None

    suffix = Path(urlsplit(location).path).suffix.lower()
    try:
        sections = extract_sections(content, content_type, location)
    except Exception as e:
        print(f"  Section extract FAIL {location[:70]}: {e}")
        return None

    text = "\n".join(s["text"] for s in sections)
    # Truncar para não estourar memória, mas manter mínimo útil
    if len(text) > 50000:
        text = text[:50000] + "\n... [texto truncado]"

    title_match = re.search(r"<title>([^<]+)</title>", content.decode("utf-8-sig", errors="replace"), re.IGNORECASE)
    title = title_match.group(1).strip() if title_match else urlsplit(location).hostname or url

    return {
        "title": title,
        "url": location,
        "text": text,
        "source_type": "web",
        "origin": "rag-bib-web",
        "doc_id": "",  # será preenchido depois
        "theme": "",
        "retrieved": date.today().isoformat(),
    }


def build_from_bib(bib_path: Path, out_base: Path, dry_run: bool = False, books_only: bool = False) -> dict:
    """Constrói documento extraído do rag.bib e retorna stats.

    Args:
        bib_path: caminho para relatorio/rag.bib
        out_base: diretório base (data/rag/)
        dry_run: se True, só mostra o que seria feito
        books_only: se True, processa apenas as entradas @book (usado para re-integrar
            os livros depois de build_corpus reescrever o corpus.jsonl; idempotente)

    Returns:
        dict com stats: {entries_total, mapped_themes, wiki_success, web_success, web_fail}
    """
    entries = parse_rag_bib(bib_path)
    print(f"[RAG-BIB] {len(entries)} fontes no bib processadas.")

    session = requests.Session()
    session.headers["User-Agent"] = rag_config.WIKI_USER_AGENT

    stats = {
        "entries_total": len(entries),
        "mapped_themes": set(),
        "wiki_success": [],
        "wiki_fail": [],
        "web_success": [],
        "web_fail": [],
        "book_success": [],
        "book_fail": [],
        "skipped_no_theme": [],
    }

    # Carregar corpus existente do tema Cibersegurança para idempotência
    cyber_theme_dir = out_base / slugify("Ciberseguranca")
    existing_book_docs = set()
    if cyber_theme_dir.is_dir():
        corpus_path = cyber_theme_dir / "corpus.jsonl"
        if corpus_path.is_file():
            for line in corpus_path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    doc = json.loads(line)
                    if doc.get("doc_id", "").startswith("livro_"):
                        existing_book_docs.add(doc["doc_id"])

    for i, entry in enumerate(entries):
        key = entry["key"]
        etype = entry.get("type", "online")
        theme = map_theme(key, etype)

        if not theme:
            stats["skipped_no_theme"].append(key)
            continue

        stats["mapped_themes"].add(theme)
        theme_dir = out_base / slugify(theme)
        theme_dir.mkdir(parents=True, exist_ok=True)

        # @book entries — extração de PDF local
        if entry["type"] == "book":
            doc_id = f"livro_{key}"
            if doc_id in existing_book_docs:
                stats["book_success"].append({"key": key, "theme": theme, "title": entry.get("title", key), "skipped": "already in corpus"})
                continue

            text = extract_book_text(key)
            if text:
                doc = {
                    "title": entry.get("title", key),
                    "url": "",
                    "revision": "",
                    "text": text,
                    "doc_id": doc_id,
                    "theme": slugify(theme),  # normaliza para "ciberseguranca"
                    "retrieved": date.today().isoformat(),
                    "origin": "livro",
                }
                stats["book_success"].append({"key": key, "theme": theme, "title": entry.get("title", key), "chars": len(text)})
                if not dry_run:
                    save_book_doc(theme_dir, doc, key)
            else:
                stats["book_fail"].append({"key": key, "theme": theme, "title": entry.get("title", key)})
            continue

        # @online entries
        url = entry["url"]
        is_wiki_en = "en.wikipedia.org/wiki/" in url
        is_wiki_other = ".wikipedia.org/wiki/" in url

        if is_wiki_en:
            # Extrair título da URL
            en_title = urlsplit(url).path.split("/")[-1].replace("_", " ")

            # Título PT: usar a correspondência curada (WIKI_PT_TITLE); em falta,
            # cai na pesquisa automática em pt.wikipedia (MANUAL_PTITLE).
            pt_title = WIKI_PT_TITLE.get(key)
            if pt_title is None:
                pt_query = MANUAL_PTITLE.get(en_title, en_title.lower())
                pt_title = search_pt_title(session, pt_query, limit=3)

            if pt_title:
                # Materializar o artigo PT como documento JSON 1:1 do rag.bib
                # (não mexe no corpus.jsonl; o merge_all_corpora recolhe os rag_bib_*.json).
                try:
                    art = fetch_article(session, pt_title)
                except Exception as e:
                    art = None
                    print(f"  [wiki] {key}: erro a obter '{pt_title}': {type(e).__name__}: {e}")
                if art and art.get("text"):
                    doc = {
                        "title": art["title"],
                        "url": art.get("url", url),
                        "text": art["text"],
                        "revision": art.get("revision", ""),
                        "source_type": "wiki-pt",
                        "origin": "rag-bib-wiki-pt",
                        "doc_id": key,
                        "theme": theme,
                        "retrieved": date.today().isoformat(),
                    }
                    stats["wiki_success"].append({"key": key, "theme": theme,
                                                  "en_title": en_title, "pt_title": art["title"],
                                                  "chars": len(art["text"])})
                    if not dry_run:
                        save_web_doc(theme_dir, doc, key)
                        append_seed(theme_dir, art["title"])
                else:
                    stats["wiki_fail"].append({"key": key, "theme": theme,
                                                "en_title": en_title, "pt_title": pt_title,
                                                "reason": "artigo sem prosa"})
            else:
                stats["wiki_fail"].append({"key": key, "theme": theme, "en_title": en_title})
            time.sleep(rag_config.WIKI_PAUSE_SECONDS)

        elif is_wiki_other:
            # Já é Wiki em outra língua — tentar traduzir ou pular
            other_lang = urlsplit(url).netloc.split(".")[0]
            stats["skipped_no_theme"].append(f"{key} (wik-{other_lang})")

        else:
            # Fonte web direta
            doc = fetch_web_source(session, url)
            if doc:
                # PDFs não têm tag <title>; usar o título declarado no bib (canónico)
                doc["title"] = entry.get("title") or doc["title"]
                doc["theme"] = theme
                doc["doc_id"] = f"wb{i:03d}"
                stats["web_success"].append({"key": key, "theme": theme, "title": doc["title"]})
                if not dry_run:
                    save_web_doc(theme_dir, doc, key)
            else:
                stats["web_fail"].append({"key": key, "theme": theme, "url": url})

    # Escreve estatísticas (sets → listas para serialização JSON)
    report_base = bib_path.parent.parent / "data" / "rag"
    report = Path(report_base) / "_bib_integration_report.json"
    if not dry_run:
        stats_out = {k: (list(v) if isinstance(v, set) else v) for k, v in stats.items()}
        report.write_text(json.dumps(stats_out, ensure_ascii=False, indent=2), encoding="utf-8")

    return stats


def append_seed(theme_dir: Path, title: str) -> None:
    """Acrescenta título encontrado ao seeds.txt existente (ou cria novo)."""
    seeds_file = theme_dir / "seeds.txt"
    existing = []
    if seeds_file.is_file():
        existing = seeds_file.read_text(encoding="utf-8").splitlines()
    new_line = f"# fonte extraída do rag.bib ({title})"
    if new_line not in existing:
        existing.append(new_line)
        existing.append(title)
    seeds_file.write_text("\n".join(existing) + "\n", encoding="utf-8")
    print(f"  ✓ Seed appended to {seeds_file.name}: {title}")


def save_web_doc(theme_dir: Path, doc: dict, entry_key: str) -> None:
    """Salva documento web como arquivo JSON separado."""
    safe_key = entry_key.replace("/", "_").replace(":", "_")
    doc_file = theme_dir / f"rag_bib_{safe_key}.json"
    doc_file.write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"  ✓ Web doc saved: {doc_file.name} ({len(doc['text'])} chars)")


def save_book_doc(theme_dir: Path, doc: dict, entry_key: str) -> None:
    """Acrescenta documento livro ao corpus.jsonl do tema (idempotente: substitui existente)."""
    corpus_path = theme_dir / "corpus.jsonl"
    existing = []
    if corpus_path.is_file():
        for line in corpus_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                d = json.loads(line)
                if d.get("doc_id") != doc["doc_id"]:
                    existing.append(d)
    existing.append(doc)
    with corpus_path.open("w", encoding="utf-8") as stream:
        for d in existing:
            stream.write(json.dumps(d, ensure_ascii=False) + "\n")
    print(f"  ✓ Book doc appended to corpus.jsonl: {doc['doc_id']} ({len(doc['text'])} chars)")


if __name__ == "__main__":
    import sys
    from pathlib import Path

    root = Path(__file__).resolve().parent.parent
    bib_path = root / "relatorio" / "rag.bib"
    out_base = root / "data" / "rag"

    dry = "--dry-run" in sys.argv
    print(f"[RAG-BIB INTEGRATE] bib={bib_path} out={out_base} dry={dry}\n")
    stats = build_from_bib(bib_path, out_base, dry_run=dry)

    print(f"\n{'='*60}")
    print(f"STATS:")
    print(f"  Total entries:      {stats['entries_total']}")
    print(f"  Themes mapped:      {', '.join(sorted(stats['mapped_themes']))}")
    print(f"  Wiki success:       {len(stats['wiki_success'])}")
    print(f"  Wiki fail:          {len(stats['wiki_fail'])}")
    print(f"  Web success:        {len(stats['web_success'])}")
    print(f"  Web fail:           {len(stats['web_fail'])}")
    print(f"  Book success:       {len(stats['book_success'])}")
    print(f"  Book fail:          {len(stats['book_fail'])}")
    print(f"  Skipped no-theme:   {len(stats['skipped_no_theme'])}")
    print(f"{'='*60}")
