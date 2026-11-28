"""Descobre fontes académicas (via Crossref) para expandir o rag.bib.

Uso:  .\\.venv\\Scripts\\python.exe scripts\\rag_source_hunt.py
      (opcional: um ou mais nomes de tema entre parênteses, ex.: vinhos tenis)

Para cada tema do dataset, consulta a API do Crossref, exige que o título
contenha um token característico do tema (evita resultados fora de contexto),
verifica que o DOI resolve numa página HTML alcançável (GET) e guarda os
candidatos em data/rag/_source_candidates.json com BibTeX pronto.

Nada é acrescentado ao relatorio/rag.bib automaticamente — a seleção final é manual.
"""
from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "rag" / "_source_candidates.json"

# tema -> (prefixo da chave no rag.bib, consultas Crossref, tokens que o título deve conter)
THEMES: dict[str, tuple[str, list[str], list[str]]] = {
    "Corpo Humano e Anatomia": ("anatomia",
                                ["human anatomy physiology", "organ systems human body"],
                                ["anatom", "physiology", "organ"]),
    "Animais": ("animais",
                ["animal biodiversity conservation", "wildlife population ecology"],
                ["biodivers", "animal", "species", "wildlife", "ecosystem"]),
    "Basquetebol": ("basket",
                    ["basketball performance training", "basketball physical fitness"],
                    ["basketball"]),
    "Cinema": ("cinema",
               ["history of cinema film", "film studies narrative"],
               ["film", "cinema", "cinemat"]),
    "F1": ("f1",
           ["Formula One racing aerodynamics", "Formula 1 vehicle dynamics"],
           ["formula", "f1", "race car", "racing car"]),
    "Filosofia": ("filosofia",
                  ["philosophy of mind", "epistemology knowledge"],
                  ["philosoph", "epistemolog", "mind"]),
    "Mitologia Grega": ("mitologia",
                        ["Greek mythology", "ancient Greek religion myth"],
                        ["myth", "greek", "religion"]),
    "Cibersegurança": ("cyber",
                       ["cybersecurity machine learning detection", "network intrusion detection"],
                       ["cyber", "intrusion", "malware", "security"]),
    "Futebol": ("futebol",
                ["football player performance", "soccer match analysis"],
                ["football", "soccer"]),
    "Gastronomia": ("gastronomia",
                    ["gastronomy food culture heritage", "culinary traditions"],
                    ["gastron", "culinar", "food culture"]),
    "Geografia de Portugal": ("portugal",
                              ["Portugal climate change hydrology", "Portugal drought agriculture"],
                              ["portugal"]),
    "Geografia do Brasil": ("brasil",
                           ["Brazil Amazon biomes", "Brazil deforestation forest"],
                           ["brazil", "amazon"]),
    "Tradições Académicas de Coimbra": ("coimbra",
                                        ["University of Coimbra", "Coimbra academic tradition"],
                                        ["coimbra", "university of coimbra"]),
    "Tradições e festas": ("festas",
                           ["intangible cultural heritage festival", "folk festival traditions"],
                           ["festiv", "heritage", "tradition", "celebrat"]),
    "História de Portugal": ("historia",
                             ["history of Portugal", "medieval Portugal kingdom"],
                             ["portugal", "medieval"]),
    "Videojogos": ("jogos",
                   ["video game research", "video games digital culture"],
                   ["video game", "videogame", "gaming", "videojogo"]),
    "Motorizações e Energia Automóvel": ("motores",
                                          ["electric vehicle battery", "internal combustion engine performance"],
                                          ["vehicle", "battery", "combustion", "engine"]),
    "Jogos Olímpicos": ("olimpicos",
                        ["Olympic Games performance", "elite athletes training olympic"],
                        ["olymp", "athlet", "sports"]),
    "Países": ("paises",
               ["demographic transition population", "world population projections"],
               ["population", "demograph"]),
    "Pintura": ("pintura",
                ["painting art history pigment", "oil painting conservation"],
                ["painting", "pigment", "art"]),
    "Ténis": ("tenis",
              ["tennis performance biomechanics", "tennis player physical"],
              ["tennis"]),
    "Teologia e Filosofia": ("teologia",
                             ["Thomas Aquinas theology", "medieval scholastic theology"],
                             ["theolog", "aquinas", "soul", "faith"]),
    "Vinhos": ("vinhos",
               ["wine terroir quality", "Portuguese wine viticulture"],
               ["wine", "viticul", "terroir"]),
}

OA_HINTS = ("mdpi.com", "plos.org", "frontiersin.org", "nature.com", "arxiv.org",
            "pmc.ncbi.nlm.nih.gov", "ncbi.nlm.nih.gov", "who.int", "un.org", "fao.org",
            "copernicus", "doi.org", "econstor")

session = requests.Session()
session.headers["User-Agent"] = "LECD-PLN-rag-source-hunt/1.0 (research-bibliography lookup)"


def crossref_get(url: str, params: dict, retries: int = 3) -> requests.Response:
    """GET ao Crossref com backoff em 429 (respeita Retry-After) e 5xx."""
    for attempt in range(retries + 1):
        r = session.get(url, params=params, timeout=30)
        if r.status_code in (429, 500, 502, 503, 504):
            if attempt == retries:
                break
            retry_after = r.headers.get("Retry-After", "")
            wait = float(retry_after) if retry_after.isdigit() else min(5 * 2 ** attempt, 30)
            print(f"  [crossref] {r.status_code}; a esperar {wait:.0f}s (tentativa {attempt + 1})...")
            time.sleep(wait)
            continue
        r.raise_for_status()
        return r
    r.raise_for_status()
    return r


def crossref_search(query: str, rows: int = 8) -> list[dict]:
    url = "https://api.crossref.org/works"
    params = {"query.bibliographic": query, "rows": rows,
              "select": "DOI,title,container-title,published-online,URL,is-referenced-by-count"}
    # Nota: o Crossref devolve por relevância quando há query.bibliographic, sem 'sort'.
    r = crossref_get(url, params)
    items = r.json().get("message", {}).get("items", [])
    out = []
    for it in items:
        doi = (it.get("DOI") or "").strip()
        title = " ".join((it.get("title") or [""])[0].split())
        if not title or not doi or doi.lower().startswith("10.1000/"):
            continue
        out.append({
            "doi": doi,
            "title": title,
            "journal": " ".join((it.get("container-title") or [""])[:1]).split(";")[0].strip(),
            "year": (it.get("published-online") or {}).get("date-parts", [[None]])[0][0],
            "cited_by": it.get("is-referenced-by-count", 0),
        })
    return out


def relevant(candidate: dict, tokens: list[str]) -> bool:
    blob = f"{candidate['title']} {candidate.get('journal', '')}".lower()
    return any(tok in blob for tok in tokens)


def verify_url(doi: str) -> tuple[bool, str]:
    try:
        r = session.get(f"https://doi.org/{doi}", allow_redirects=True, timeout=25, stream=True)
        ctype = r.headers.get("Content-Type", "")
        host = r.url.split("/")[2]
        r.close()
        if r.status_code == 200 and "html" in ctype.lower():
            return True, host
        return False, f"HTTP {r.status_code}"
    except Exception as e:  # noqa: BLE001
        return False, f"{type(e).__name__}: {e}"


def bib_escape(text: str) -> str:
    return text.replace("&", r"\&")


def make_key(prefix: str, title: str, used: set[str]) -> str:
    base = f"fonte-{prefix}-" + "-".join(re.sub(r"[^a-z0-9]+", "-", title.lower()).split("-")[:4]).strip("-")
    key, n = base, 2
    while key in used:
        key, n = f"{base}-{n}", n + 1
    used.add(key)
    return key


def main() -> None:
    only = [t.lower() for t in sys.argv[1:]] or None
    report: dict[str, dict] = {}
    for theme, (prefix, queries, tokens) in THEMES.items():
        if only and theme.lower() not in only:
            continue
        candidates: list[dict] = []
        for q in queries:
            try:
                hits = crossref_search(q)
            except Exception as e:  # noqa: BLE001
                print(f"  [crossref] erro ({q}): {e}")
                time.sleep(5)
                continue
            for h in hits:
                if any(h["doi"] in c["doi"] for c in candidates):
                    continue
                if not relevant(h, tokens):
                    continue
                ok, host = verify_url(h["doi"])
                if not ok:
                    continue
                h["ok"] = True
                h["host"] = host
                h["oa_hint"] = any(hint in host for hint in OA_HINTS)
                candidates.append(h)
                time.sleep(0.5)
                if len(candidates) >= 4:
                    break
            if len(candidates) >= 4:
                break
            time.sleep(2)  # folga entre consultas para evitar 429
        candidates.sort(key=lambda c: (not c.get("oa_hint", False), -c.get("cited_by", 0)))
        used_keys: set[str] = set()
        for c in candidates:
            c["bib_key"] = make_key(prefix, c["title"], used_keys)
            c["bibtex"] = (f"@online{{{c['bib_key']},\n"
                           f"    title = {{{bib_escape(c['title'])}}},\n"
                           f"    url = {{https://doi.org/{c['doi']}}},\n"
                           f"    urldate = {{2026-11-27}}\n"
                           f"}}")
        report[theme] = {"prefix": prefix, "candidates": candidates}
        print(f"\n== {theme} ({prefix}) ==")
        if not candidates:
            print("  (sem candidatos verificáveis)")
        for c in candidates:
            print(f"  [{'OA' if c.get('oa_hint') else '  '}] {c['cited_by']:>4}×  {c.get('year') or '?'}  {c['title'][:70]!r}")
            print(f"         DOI {c['doi']}  ({c['host']})")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nGuardado em {OUT}")
    total = sum(len(v["candidates"]) for v in report.values())
    print(f"Candidatos verificados: {total}")
    if total:
        print("\n--- BibTeX pronto (revisa antes de colar no relatorio/rag.bib) ---")
        for v in report.values():
            for c in v["candidates"]:
                print(c["bibtex"] + "\n")


if __name__ == "__main__":
    main()
