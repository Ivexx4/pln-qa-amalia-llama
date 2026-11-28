"""Mostra um excerto do conteúdo visível de cada candidata 'low' em _source_candidates.json.

Uso:  .\\.venv\\Scripts\\python.exe scripts\\rag_preview_lows.py
Para cada candidata com class == "low", vai ao URL, tira script/style/tags e
imprime um excerto dos primeiros ~600 caracteres de texto útil, para decidir
manualmente se merece entrar no corpus.
"""
from __future__ import annotations

import json
import re
import sys
import time
from html.parser import HTMLParser
from pathlib import Path

import requests

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parent.parent
CANDIDATES = ROOT / "data" / "rag" / "_source_candidates.json"
EXCERPT = 600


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


def excerpt(url: str, session: requests.Session) -> str:
    try:
        r = session.get(url, allow_redirects=True, timeout=25)
        parser = VisibleText()
        parser.feed(r.text[:400_000])
        text = re.sub(r"\s+", " ", " ".join(parser.parts)).strip()
        return text[:EXCERPT] + ("…" if len(text) > EXCERPT else "")
    except Exception as e:  # noqa: BLE001
        return f"(falha a obter: {type(e).__name__})"


def main() -> None:
    data = json.loads(CANDIDATES.read_text(encoding="utf-8"))
    session = requests.Session()
    session.headers["User-Agent"] = "Mozilla/5.0 (LECD-PLN corpus source check)"

    for theme, entry in data.items():
        lows = [c for c in entry["candidates"] if c.get("class") == "low"]
        if not lows:
            continue
        print(f"\n{'=' * 72}\n== {theme} ==\n{'=' * 72}")
        for c in lows:
            url = c.get("url") or f"https://doi.org/{c['doi']}"
            print(f"\n• {c['title']}")
            print(f"  fonte: {c.get('journal') or c['host']}  ({c['host']})  ~{c['words']} palavras")
            print(f"  DOI: {c['doi']}")
            print(f"  URL: {url}")
            print(f"  excerto: {excerpt(url, session)}")
            time.sleep(0.25)


if __name__ == "__main__":
    main()
