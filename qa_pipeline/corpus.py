"""Coleção externa: ingestão explícita, snapshots e proveniência, sem referências QA."""
from __future__ import annotations

import csv
import hashlib
import http.client
import io
import ipaddress
import json
import re
import socket
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import quote, urljoin, urlsplit
from urllib.robotparser import RobotFileParser

from . import cache, config

USER_AGENT = "PLN-RAG/1.0"
MAX_BYTES = 20 * 1024 * 1024


def fingerprint(value) -> str:
    return cache.digest_text(json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")))


def save_json(path: Path, value) -> None:
    """Escrita atómica para permitir retoma após interrupção."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for attempt in range(10):
        try:
            temporary.replace(path)
            break
        except PermissionError:
            if attempt == 9:
                raise
            time.sleep(0.05)


def read_json(path: Path):
    for attempt in range(10):
        try:
            return json.loads(Path(path).read_text(encoding="utf-8"))
        except PermissionError:
            if attempt == 9:
                raise
            time.sleep(0.05)


def public_address(url: str) -> tuple[str, int, str]:
    parts = urlsplit(url)
    if parts.scheme not in {"https", "http"} or not parts.hostname or parts.username or parts.password:
        raise ValueError(f"URL público HTTP(S) inválido: {url}")
    port = parts.port or (443 if parts.scheme == "https" else 80)
    if port not in {80, 443}:
        raise ValueError("Só são permitidas as portas HTTP/HTTPS usuais.")
    addresses = sorted({item[4][0] for item in socket.getaddrinfo(parts.hostname, port, type=socket.SOCK_STREAM)})
    if not addresses or any(not ipaddress.ip_address(address).is_global
                            or ipaddress.ip_address(address).is_multicast for address in addresses):
        raise ValueError(f"Endereço privado ou não público bloqueado: {parts.hostname}")
    return parts.hostname, port, addresses[0]


class Downloader:
    """HTTP limitado, sem proxies, com DNS validado e fixado por ligação."""

    def __init__(self, interval=1.0, timeout=30, max_bytes=MAX_BYTES):
        self.interval, self.timeout, self.max_bytes = interval, timeout, max_bytes
        self.last_request = {}
        self.robots = {}

    def _request(self, url):
        host, port, address = public_address(url)
        delay = self.interval - (time.monotonic() - self.last_request.get(host, 0))
        if delay > 0:
            time.sleep(delay)
        connection_type = http.client.HTTPSConnection if urlsplit(url).scheme == "https" else http.client.HTTPConnection
        connection = connection_type(host, port, timeout=self.timeout)
        # Fixar o IP validado evita uma segunda resolução DNS; TLS verifica o hostname original.
        connection._create_connection = lambda _, timeout, source_address=None: socket.create_connection(
            (address, port), timeout, source_address)
        try:
            parts = urlsplit(url)
            target = quote(parts.path or "/", safe="/%:@!$&'()*+,;=-._~")
            if parts.query:
                target += "?" + quote(parts.query, safe="%=&/:?@!$'()*+,;~-._")
            connection.request("GET", target, headers={"User-Agent": USER_AGENT, "Accept-Encoding": "identity"})
            response = connection.getresponse()
            headers = {key.lower(): value for key, value in response.getheaders()}
            if int(headers.get("content-length", "0")) > self.max_bytes:
                raise ValueError("Documento excede o limite de tamanho.")
            content = response.read(self.max_bytes + 1)
            if len(content) > self.max_bytes:
                raise ValueError("Documento excede o limite de tamanho.")
            return response.status, headers, content
        finally:
            connection.close()
            self.last_request[host] = time.monotonic()

    def _allowed(self, url):
        parts = urlsplit(url)
        origin = f"{parts.scheme}://{parts.netloc}"
        if origin not in self.robots:
            robot_url = origin + "/robots.txt"
            for _ in range(6):
                status, headers, body = self._request(robot_url)
                if status in {301, 302, 303, 307, 308}:
                    robot_url = urljoin(robot_url, headers.get("location", ""))
                    continue
                parser = RobotFileParser()
                if status == 404:
                    parser.parse([])
                elif status == 200:
                    parser.parse(body.decode("utf-8", errors="replace").splitlines())
                else:
                    raise ValueError(f"Não foi possível verificar robots.txt: HTTP {status}")
                self.robots[origin] = parser
                break
            else:
                raise ValueError("Demasiados redirecionamentos em robots.txt.")
        parser = self.robots[origin]
        if not parser.can_fetch(USER_AGENT, url):
            raise ValueError(f"Recolha não permitida por robots.txt: {url}")
        crawl_delay = parser.crawl_delay(USER_AGENT) or parser.crawl_delay("*") or 0
        self.interval = max(self.interval, crawl_delay)

    def fetch(self, url):
        for _ in range(6):
            public_address(url)
            self._allowed(url)
            status, headers, content = self._request(url)
            if status in {301, 302, 303, 307, 308}:
                if not headers.get("location"):
                    raise ValueError("Redirecionamento sem destino.")
                url = urljoin(url, headers["location"])
                continue
            if status != 200:
                raise ValueError(f"HTTP {status}: {url}")
            return content, headers.get("content-type", ""), url
        raise ValueError("Demasiados redirecionamentos.")


def load_catalog(path):
    path = Path(path).resolve()
    catalog = read_json(path)
    if catalog.get("version") != 1 or not isinstance(catalog.get("sources"), list):
        raise ValueError("Catálogo inválido: version=1 e lista sources obrigatórias.")
    seen = set()
    for source in catalog["sources"]:
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", source.get("id", "")) or source["id"] in seen:
            raise ValueError("Identificador de fonte inválido ou repetido.")
        seen.add(source["id"])
        if bool(source.get("url")) == bool(source.get("path")):
            raise ValueError("Cada fonte exige exatamente um URL ou caminho local.")
        if (not isinstance(source.get("themes"), list) or not source["themes"]
                or not all(isinstance(theme, str) and theme.strip() for theme in source["themes"])
                or not source.get("title") or not source.get("language")):
            raise ValueError("Cada fonte exige themes, title e language.")
        if source.get("url"):
            parts = urlsplit(source["url"])
            if (parts.scheme not in {"http", "https"} or not parts.hostname or parts.path in {"", "/"}
                    or parts.username or parts.password):
                raise ValueError("Indicar uma página substantiva HTTP(S), não a página inicial.")
    return catalog


def local_path(source, catalog_path):
    path = (Path(catalog_path).resolve().parent / source["path"]).resolve()
    forbidden = [config.ROOT_DIR / name for name in ("results", "relatorio", ".venv", ".git")]
    if any(path.is_relative_to(folder.resolve()) for folder in forbidden):
        raise ValueError("Resultados e relatórios do projeto não podem alimentar o RAG.")
    if path in {config.TRAIN_PATH.resolve(), config.TEST_PATH.resolve()} or path.name.startswith("relatorio-meta"):
        raise ValueError("Dataset ou relatório QA não permitido como fonte.")
    if path.suffix.lower() not in {".txt", ".md", ".html", ".htm", ".pdf"}:
        raise ValueError("Formato local não suportado: usar PDF, TXT, Markdown ou HTML.")
    if path.stat().st_size > MAX_BYTES:
        raise ValueError("Documento local excede o limite de tamanho.")
    return path


def extract_sections(content: bytes, content_type: str, location: str):
    suffix = Path(urlsplit(location).path).suffix.lower()
    if content.startswith(b"%PDF") or suffix == ".pdf" or "application/pdf" in content_type:
        from pypdf import PdfReader
        reader = PdfReader(io.BytesIO(content))
        sections = [{"section": f"Página {i}", "page": i, "text": page.extract_text() or ""}
                    for i, page in enumerate(reader.pages, 1)]
    elif suffix in {".html", ".htm"} or "html" in content_type:
        import trafilatura
        text = trafilatura.extract(content, include_comments=False, include_tables=True) or ""
        sections = [{"section": "Conteúdo principal", "page": 0, "text": text}]
    elif suffix in {".txt", ".md"} or "text/plain" in content_type:
        sections = [{"section": "Documento", "page": 0, "text": content.decode("utf-8-sig")}]
    else:
        raise ValueError(f"Tipo de conteúdo não suportado: {content_type}")
    for section in sections:
        section["text"] = "\n".join(line.strip() for line in section["text"].splitlines() if line.strip())
    sections = [section for section in sections if section["text"]]
    joined = "\n".join(section["text"] for section in sections)
    if len(joined) < 100:
        raise ValueError("Texto insuficiente; PDF digitalizado pode necessitar de OCR externo.")
    if re.search(r"Pergunta\s*\t.*(?:Resposta|Gold)", joined, re.IGNORECASE):
        raise ValueError("Detetado conteúdo tabular QA: não importar respostas de referência.")
    return sections


def coverage_rows(documents, themes, failures):
    rows = []
    for theme in sorted(themes):
        selected = [doc for doc in documents if theme in doc["themes"]]
        domains = {urlsplit(p["location"]).hostname for doc in selected for p in doc["provenance"]
                   if theme in p["themes"] and p["location"].startswith(("https://", "http://"))}
        institutions = any(p.get("specialist", False) for doc in selected for p in doc["provenance"]
                           if theme in p["themes"])
        rows.append({"Tema": theme, "documentos": len(selected), "dominios": len(domains),
                     "caracteres": sum(len(s["text"]) for doc in selected for s in doc["sections"]),
                     "falhas": sum(theme in item["themes"] for item in failures),
                     "cobertura_minima": len(selected) >= 2 and len(domains) >= 2 and institutions})
    return rows


def ingest(catalog_path, root, themes, downloader=None, *, control=None):
    """Reutiliza snapshots; uma nova versão do catálogo cria uma coleção independente."""
    catalog_path, root = Path(catalog_path), Path(root)
    catalog = load_catalog(catalog_path)
    local_hashes, local_failures = {}, {}
    for source in catalog["sources"]:
        if source.get("path"):
            try:
                local_hashes[source["id"]] = cache.digest_file(local_path(source, catalog_path))
            except (OSError, ValueError) as exc:
                local_hashes[source["id"]] = None
                local_failures[source["id"]] = str(exc)
    identity = {"catalog": catalog, "local_hashes": local_hashes, "extractor": cache.digest_file(Path(__file__))}
    out = root / fingerprint(identity)
    downloader = downloader or Downloader()
    documents, failures = {}, []
    total_sources = len(catalog["sources"])
    started = time.perf_counter()
    successful = 0
    print(f"\\n[CORPUS] A processar {total_sources} fontes...", flush=True)
    for position, source in enumerate(catalog["sources"], start=1):
        if control:
            control()
        source_started = time.perf_counter()
        snapshot = out / "snapshots" / (source["id"] + ".json")
        print(
            f"[CORPUS {position}/{total_sources}] {source['id']} "
            f"— {'snapshot existente' if snapshot.exists() else 'a recolher fonte'}",
            flush=True
        )
        try:
            if source["id"] in local_failures:
                raise ValueError(local_failures[source["id"]])
            if snapshot.exists():
                item = read_json(snapshot)
                if item["source"] != source or fingerprint(item["sections"]) != item["sections_sha256"]:
                    raise ValueError("Snapshot incompatível ou alterado.")
                raw_path = snapshot.with_suffix(".bin")
                if cache.digest_file(raw_path) != item["raw_sha256"]:
                    raise ValueError("Snapshot bruto alterado.")
            else:
                if source.get("url"):
                    content, content_type, location = downloader.fetch(source["url"])
                else:
                    path = local_path(source, catalog_path)
                    content, content_type, location = path.read_bytes(), "", str(path)
                sections = extract_sections(content, content_type, location)
                item = {"source": source, "location": location, "sections": sections,
                        "sections_sha256": fingerprint(sections),
                        "raw_sha256": hashlib.sha256(content).hexdigest(),
                        "retrieved_at": datetime.now(timezone.utc).isoformat()}
                snapshot.parent.mkdir(parents=True, exist_ok=True)
                snapshot.with_suffix(".bin").write_bytes(content)
                save_json(snapshot, item)
            doc_id = cache.digest_text("\n".join(s["text"] for s in item["sections"]))
            provenance = {**source, "location": item["location"], "retrieved_at": item["retrieved_at"],
                          "raw_sha256": item["raw_sha256"]}
            if doc_id not in documents:
                documents[doc_id] = {"id": doc_id, "title": source["title"], "sections": item["sections"],
                                     "themes": [], "provenance": []}
            documents[doc_id]["provenance"].append(provenance)
            documents[doc_id]["themes"] = sorted(set(documents[doc_id]["themes"]) | set(source["themes"]))
            successful += 1
            print(
                f"[CORPUS OK] {source['id']} concluída em "
                f"{time.perf_counter() - source_started:.1f}s",
                flush=True
            )
        except Exception as exc:
            # Uma fonte inválida não impede o registo das restantes.
            # As falhas são registadas e a cobertura mínima determina se o corpus é utilizável.
            failures.append({"id": source["id"], "themes": source["themes"], "error": str(exc)})
            print(f"[CORPUS ERRO] {source['id']}: {type(exc).__name__}: {exc}", flush=True)
        print(
            f"[CORPUS PROGRESSO] {position}/{total_sources} | "
            f"sucesso: {successful} | falhas: {len(failures)} | "
            f"documentos únicos: {len(documents)}",
            flush=True
        )
    docs = sorted(documents.values(), key=lambda doc: doc["id"])
    coverage = coverage_rows(docs, themes, failures)
    value = {"version": 1, "documents": docs, "coverage": coverage, "failures": failures,
             "complete": bool(docs) and all(row["cobertura_minima"] for row in coverage)}
    value["sha256"] = fingerprint(value)
    save_json(out / "corpus.json", value)
    with (out / "coverage.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["Tema", "documentos", "dominios", "caracteres", "falhas", "cobertura_minima"])
        writer.writeheader()
        writer.writerows(coverage)
    elapsed = time.perf_counter() - started
    complete_themes = sum(bool(row["cobertura_minima"]) for row in coverage)
    print(
        f"\\n[CORPUS FINAL] {len(docs)} documentos únicos | "
        f"{successful}/{total_sources} fontes processadas sem erro | "
        f"{len(failures)} falhas | temas cobertos: {complete_themes}/{len(coverage)} "
        f"| duração: {elapsed:.1f}s",
        flush=True
    )
    print(f"[CORPUS FINAL] Completo: {value['complete']}", flush=True)
    print(f"[CORPUS FINAL] Relatório de cobertura: {out / 'coverage.csv'}", flush=True)
    if failures:
        print(f"[CORPUS FINAL] Detalhes das falhas: {out / 'corpus.json'}", flush=True)
    return out / "corpus.json"


def load_corpus(path, require_complete=True):
    corpus = read_json(path)
    if corpus.get("sha256") != fingerprint({k: v for k, v in corpus.items() if k != "sha256"}):
        raise ValueError("Hash do corpus inválido.")
    if require_complete and not corpus["complete"]:
        raise ValueError("Corpus incompleto: consultar coverage.csv e failures em corpus.json.")
    return corpus
