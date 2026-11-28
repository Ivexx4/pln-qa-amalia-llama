"""Mede o texto efetivamente extraível de cada candidato em _source_candidates.json.

Um DOI verificado pode apontar para um paywall (a página devolve só a capa).
O pipeline do RAG só se beneficia de páginas com texto real, por isso cada
candidato recebe:
  - url:      endereço de arranque (https://doi.org/<doi>)
  - words:    nº de palavras visíveis na página após remoção de script/style
  - class:    "ok" (>=1200), "low" (>=200), "paywall" (<200)
Os resultados são gravados de volta no mesmo JSON.
"""
from __future__ import annotations

import json
import re
import time
from html.parser import HTMLParser
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent.parent
CANDIDATES = ROOT / "data" / "rag" / "_source_candidates.json"
OK_WORDS = 1200
LOW_WORDS = 200


class VisibleText(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.parts: list[str] = []
        self.skip = 0

    def handle_starttag(self, tag: str, attrs) -> None:
        if tag in ("script", "style", "noscript"):
            self.skip += 1

    def handle_endtag(self, tag: str) -> None:
        if tag in ("script", "style", "noscript") and self.skip:
            self.skip -= 1

    def handle_data(self, data: str) -> None:
        if not self.skip:
            self.parts.append(data)


def measure(url: str, session: requests.Session) -> int:
    """Nº de palavras visíveis na página (negativo se o pedido falhar)."""
    try:
        r = session.get(url, allow_redirects=True, timeout=25)
        if r.status_code != 200:
            return -1
        parser = VisibleText()
        parser.feed(r.text[:400_000])
        return len(re.findall(r"\w+", " ".join(parser.parts)))
    except Exception:  # noqa: BLE001
        return -1


def main() -> None:
    data = json.loads(CANDIDATES.read_text(encoding="utf-8"))
    session = requests.Session()
    session.headers["User-Agent"] = "Mozilla/5.0 (LECD-PLN corpus source check)"

    for entry in data.values():
        for c in entry["candidates"]:
            url = c.get("url") or f"https://doi.org/{c['doi']}"
            c["url"] = url
            words = measure(url, session)
            c["words"] = words
            c["class"] = "ok" if words >= OK_WORDS else ("low" if words >= LOW_WORDS else "paywall")
            time.sleep(0.25)

    CANDIDATES.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    for theme, entry in data.items():
        rows = [f"{c['class']:>7s}  ~{c['words']:>5d}  {c['title'][:60]} ({c['host']})"
                for c in entry["candidates"]]
        header = f"\n== {theme} =="
        print(header)
        for r in rows:
            print(f"  {r}")
    n_ok = sum(1 for e in data.values() for c in e["candidates"] if c["class"] == "ok")
    n_low = sum(1 for e in data.values() for c in e["candidates"] if c["class"] == "low")
    print(f"\nResumo: {n_ok} ok (>= {OK_WORDS} palavras), {n_low} baixas "
          f"({LOW_WORDS}-{OK_WORDS - 1}), restantes paywall/falha.")


if __name__ == "__main__":
    main()
