"""CLI do pipeline RAG (Recuperação Documental): `python main.py rag <fase> --theme "<Tema>"`.

Todos os parâmetros do RAG vivem em RagSettings (rag_settings.py). Podem vir de um ficheiro
(--config), de opções da CLI ou de --set chave=valor, por esta ordem de precedência crescente.
"""
import argparse
import importlib.metadata
import json
import re
from pathlib import Path

from . import (cache, config, llm, prompts, rag_config, rag_corpus, rag_embed, rag_settings, rag_store,
               rag_sweep, optimization_runtime)
from .analysis import analyze
from .data import load_data
from .judge import judge
from .rag_compare import export_comparison
from .rag_generation import generate_rag
from .rag_prompts import PROMPTS
from .rag_retrieval import Retriever, retrieval_summary, retrieval_table, retrieve_all
from .scoring import bert_score_layers, score
from .rag_bib_integrate import build_from_bib as _build_from_bib

STAGES = ["corpus", "index", "index-unified", "retrieve", "generate", "judge", "score", "analyze", "compare",
          "integrate-bib", "integrate-and-index", "optimize"]
ALL_STAGES = ["index", "index-unified", "retrieve", "generate", "judge", "score", "analyze", "compare"]
CODE_MODULES = ["config.py", "data.py", "cache.py", "llm.py", "prompts.py", "judge.py", "scoring.py",
                "metrics.py", "analysis.py", "stats.py", "rag_config.py", "rag_corpus.py", "rag_embed.py",
                "rag_store.py", "rag_retrieval.py", "rag_generation.py", "rag_compare.py", "rag_cli.py",
                "rag_prompts.py", "rag_settings.py"]
BASELINE_CSV = (config.RESULTS_DIR / "meta2" / "principal-ptpt" / "analises" / "both_todas_completa"
                / "all_results.csv")
SETTING_FLAGS = ["theme", "models", "judge_model", "embed_model", "chunk_chars", "chunk_overlap", "top_k",
                 "min_score", "store", "prompt"]


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="main.py rag", description="RAG com base de dados vetorial (pt-PT).")
    ap.add_argument("stage", choices=STAGES + ["all", "sweep"],
                    help="all = index..compare para uma configuração; sweep = all para cada variante de uma grelha "
                         "(o corpus é à parte)")
    group = ap.add_argument_group("parâmetros do RAG (também aceites em --config e --set)")
    group.add_argument("--config", type=Path, help="ficheiro JSON com parâmetros, p. ex. configs/rag/base.json")
    group.add_argument("--set", dest="overrides", action="append", metavar="CHAVE=VALOR",
                       help="sobrepõe um parâmetro; repetível, p. ex. --set top_k=6 --set min_score=0.4")
    group.add_argument("--theme", help='tema do dataset, p. ex. "Futebol"')
    group.add_argument("--all-themes", action="store_true",
                       help="executa a fase para cada tema do dataset, sem --theme; "
                            "p. ex. python main.py rag all --all-themes")
    group.add_argument("--models", nargs="+")
    group.add_argument("--judge-model")
    group.add_argument("--embed-model")
    group.add_argument("--chunk-chars", type=int)
    group.add_argument("--chunk-overlap", type=int)
    group.add_argument("--top-k", type=int)
    group.add_argument("--min-score", type=float, help="descarta excertos com similaridade inferior")
    group.add_argument("--store", choices=rag_settings.STORES)
    group.add_argument("--prompt", choices=sorted(PROMPTS))
    ap.add_argument("--sweep", type=Path, help="ficheiro JSON da grelha (fase sweep)")
    ap.add_argument("--optimize-command", choices=["plan", "start", "status", "pause", "resume", "stop", "finalize", "summarize"],
                    default=None,
                    help="comando de otimização DOE (por omissão: 'plan' sem --execute, 'start' com --execute)")
    group.add_argument("--campaign", help="nome da campanha de otimização DOE (por omissão vem do ficheiro de configuração)")
    group.add_argument("--execute", action="store_true",
                       help="autoriza recolha, modelos e escrita de resultados da otimização")
    group.add_argument("--background", action="store_true",
                       help="inicia o worker de otimização como processo independente com worker.log")
    group.add_argument("--simulate", action="store_true",
                       help="executa a otimização offline em modo de simulação (sem rede nem modelos)")
    ap.add_argument("--seeds", type=Path, help="sementes do corpus (por omissão data/rag/<tema>/seeds.txt)")
    ap.add_argument("--expand-links", action="store_true",
                    help="fase corpus: acrescenta artigos referidos por ligação nas páginas-semente")
    ap.add_argument("--max-links", type=int, default=10,
                    help="fase corpus: máximo de artigos acrescentados por --expand-links (por omissão 10)")
    ap.add_argument("--min-links", type=int, default=2,
                    help="fase corpus: nº mínimo de sementes que têm de ligar para um artigo (por omissão 2)")
    ap.add_argument("--bert-model", default=config.DEFAULT_BERT_MODEL)
    ap.add_argument("--bert-num-layers", type=int)
    ap.add_argument("--bert-batch-size", type=int, default=config.DEFAULT_BERTSCORE_BATCH_SIZE)
    ap.add_argument("--split", choices=["both", "train", "test"], default="both")
    ap.add_argument("--train", type=Path, default=config.TRAIN_PATH)
    ap.add_argument("--test", type=Path, default=config.TEST_PATH)
    ap.add_argument("--limit", type=int, default=0, help="usar apenas as N primeiras perguntas do tema")
    ap.add_argument("--output-dir", type=Path, default=config.RESULTS_DIR)
    ap.add_argument("--run-id", help="por omissão rag-<fingerprint dos parâmetros>")
    ap.add_argument("--baseline", type=Path, default=BASELINE_CSV,
                    help="all_results.csv da linha de base (sem recuperação) usado na comparação")
    ap.add_argument("--allow-partial", action="store_true")
    ap.add_argument("--dry-run", dest="bib_dry_run", action="store_true",
                    help="fase integrate-bib: mostra o que seria feito sem escrever ficheiros")
    ap.add_argument("--unified", action="store_true",
                    help="Usar corpus unificado (todos os temas consolidados) em vez de corpus por tema; "
                         "aplica filtro de tema na recuperação via metadados Chroma.")
    return ap


def cli_layers(args) -> list[dict]:
    """Camadas de parâmetros, da menor para a maior precedência: ficheiro, opções da CLI, --set."""
    layers = []
    if args.config:
        layers.append(rag_settings.load_config_file(args.config))
    layers.append({name: getattr(args, name) for name in SETTING_FLAGS if getattr(args, name) is not None})
    layers.append(rag_settings.parse_overrides(args.overrides))
    return layers


def _version(name: str):
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def collection_name(settings, corpus_sha: str) -> str:
    key = cache.digest_text(f"{corpus_sha}|{sorted(settings.index_params().items())}")[:12]
    return f"{rag_corpus.slugify(settings.theme)}_{key}"


def prepare_store(settings):
    """Constrói (ou reabre) o índice vetorial do corpus do tema; variantes com o mesmo índice partilham-no."""
    folder = rag_corpus.theme_dir(settings.theme)
    if not (folder / "corpus.jsonl").is_file():
        print(f"Corpus inexistente em {folder / 'corpus.jsonl'}; a construir automaticamente...")
        seeds_path = folder / "seeds.txt"
        if not seeds_path.is_file():
            # Se não houver seeds.txt específico, tenta ler do ficheiro de sementes integrado ou cria por defeito
            folder.mkdir(parents=True, exist_ok=True)
            seeds_path.write_text(f"?{settings.theme}\n", encoding="utf-8")
        rag_corpus.build_corpus(settings.theme, rag_corpus.read_seeds(seeds_path), folder)
    docs = rag_corpus.load_corpus(folder)
    chunks = rag_corpus.chunk_corpus(docs, size=settings.chunk_chars, overlap=settings.chunk_overlap)
    name = collection_name(settings, rag_corpus.corpus_digest(folder))
    if settings.store == "chroma":
        store = rag_store.ChromaStore(folder / "chroma", name)
    else:
        print("Aviso: o índice em memória não é persistente; os embeddings são recalculados.")
        store = rag_store.MemoryStore()
    if not store.count():
        print(f"{len(docs)} documentos -> {len(chunks)} excertos; a calcular embeddings ({settings.embed_model}).")
        vectors = rag_embed.embed_all(settings.embed_model, [c["text"] for c in chunks])
        rag_store.build_index(store, chunks, vectors)
    else:
        rag_store.build_index(store, chunks, [None] * len(chunks))  # só valida a contagem
    if isinstance(store, rag_store.ChromaStore):
        store.wait_ready(verbose=True)
    print(f"Índice '{name}' com {store.count()} excertos.")
    return store, docs, chunks


def build_unified_store(settings):
    """Constrói (ou reabre) o índice vetorial unificado de todos os temas."""
    folder = rag_corpus.unified_corpus_path()
    docs = rag_corpus.load_unified_corpus()
    # Prefixar doc_id para evitar colisões de chunk_ids entre temas
    for doc in docs:
        if "theme" in doc and not doc["doc_id"].startswith(f"{rag_corpus.slugify(doc['theme'])}__"):
            doc["doc_id"] = f"{rag_corpus.slugify(doc['theme'])}__{doc['doc_id']}"
    # Mapeamento doc_id -> theme para propagação aos excertos
    _theme_of = {doc["doc_id"]: doc.get("theme") for doc in docs if "theme" in doc}
    chunks = rag_corpus.chunk_corpus(docs, size=settings.chunk_chars, overlap=settings.chunk_overlap)
    # Propagar o campo "theme" para cada excerto (o corpus unificado armazena-no nos docs,
    # mas chunk_document() não o inclui; sem isto o filtro by-theme do retriever falha).
    for c in chunks:
        src_doc_id = c.get("doc_id", "")
        theme = _theme_of.get(src_doc_id)
        if theme is not None:
            c["theme"] = theme
    name = f"unified_{cache.digest_text(json.dumps(settings.index_params(), sort_keys=True))[:12]}"
    store_dir = rag_config.RAG_DIR / "indexes" / "unified"
    if settings.store == "chroma":
        store = rag_store.ChromaStore(store_dir, name)
    else:
        print("Aviso: o índice em memória não é persistente; os embeddings são recalculados.")
        store = rag_store.MemoryStore()
    if not store.count():
        print(f"{len(docs)} documentos unificados -> {len(chunks)} excertos; "
              f"a calcular embeddings ({settings.embed_model}).")
        vectors = rag_embed.embed_all(settings.embed_model, [c["text"] for c in chunks])
        rag_store.build_index(store, chunks, vectors, per_theme=False)
    else:
        rag_store.build_index(store, chunks, [None] * len(chunks), per_theme=False)
    if isinstance(store, rag_store.ChromaStore):
        store.wait_ready(verbose=True)
    print(f"Índice unificado '{name}' com {store.count()} excertos.")
    return store, docs, chunks


def build_manifest(args, settings, digests: dict, folder: Path, n_chunks: int, is_unified: bool = False) -> dict:
    # Em modo unificado, o manifesto referencia o hash do corpus unificado
    # (o corpus.jsonl por tema pode não existir, p. ex. quando só há fontes web/bib).
    corpus_sha = rag_corpus.unified_corpus_digest() if is_unified else rag_corpus.corpus_digest(folder)
    return {
        "version": 2, "mode": "meta3-rag", "settings": settings.to_dict(),
        "datasets": {name: {"path": str(p.resolve()), "sha256": cache.digest_file(p.resolve())}
                     for name, p in (("train", args.train), ("test", args.test))},
        "ollama_model_digests": digests,
        "corpus": {"sha256": corpus_sha, "chunks": n_chunks, "unified": is_unified},
        "generation": {"system_prompt": PROMPTS[settings.prompt], "fallback_prompt": prompts.SYSTEM_PROMPT,
                       "temperature": config.TEMPERATURE, "seed": config.SEED,
                       "max_tokens": config.GEN_MAX_TOKENS},
        "judgement": {"prompt": prompts.JUDGE_PROMPT, "cache_version": config.JUDGE_CACHE_VERSION},
        "metrics": {"bert_model": args.bert_model,
                    "bert_num_layers": bert_score_layers(args.bert_model, args.bert_num_layers),
                    "names": config.METRICS},
        "versions": {name: _version(name) for name in ("numpy", "pandas", "requests", "chromadb", "scipy",
                                                       "torch", "bert-score")},
        "source_sha256": {name: cache.digest_file(Path(__file__).parent / name) for name in CODE_MODULES},
    }


def select_questions(args, settings):
    df = load_data(args.train, args.test, args.split)
    df = df[df["Tema"] == settings.theme]
    if df.empty:
        raise ValueError(f"Tema sem perguntas: {settings.theme}")
    return df.head(args.limit) if args.limit else df


def dataset_themes(args) -> list[str]:
    """Temas presentes no dataset, em ordem alfabética."""
    df = load_data(args.train, args.test, args.split)
    return sorted(df["Tema"].dropna().unique().tolist())


def run_variant(args, settings, run_id: str, stages: list[str], store_cache: dict | None = None,
                is_unified: bool = False) -> Path:
    """Executa as fases pedidas para uma configuração; devolve a pasta das análises."""
    df = select_questions(args, settings)
    folder = rag_corpus.theme_dir(settings.theme)
    run_dir = args.output_dir.resolve() / "meta3" / run_id
    scope = (f"{args.split}_{rag_corpus.slugify(settings.theme)}_"
             + (f"limite_{args.limit}" if args.limit else "todas"))
    out = run_dir / "analises" / (scope + ("_parcial" if args.allow_partial else "_completa"))

    store = chunks = None
    if {"index", "index-unified", "retrieve"} & set(stages):
        key = tuple(sorted(settings.index_params().items())) + (settings.store, settings.theme)
        if store_cache is not None and key in store_cache:
            store, chunks = store_cache[key]
        elif args.unified:
            # O índice unificado é partilhado por todos os temas, pelo que a chave
            # do cache NÃO inclui o tema: um único store serve os 23 temas.
            _uni_key = ("unified", tuple(sorted(settings.index_params().items())), settings.store)
            if store_cache is not None and _uni_key in store_cache:
                store, _docs, chunks = store_cache[_uni_key]
            else:
                store, _docs, chunks = build_unified_store(settings)
                if store_cache is not None:
                    store_cache[_uni_key] = (store, _docs, chunks)
        else:
            store, _, chunks = prepare_store(settings)
            if store_cache is not None:
                store_cache[key] = (store, chunks)
    if stages == ["index"] or stages == ["index-unified"]:
        return out

    if {"retrieve", "generate", "judge"} & set(stages):
        digests = llm.model_digests(list(settings.models) + [settings.judge_model, settings.embed_model])
        if chunks is None:
            if is_unified:
                # Em modo unificado não há corpus.jsonl por tema; usa o corpus unificado
                # (o índice foi/será construído a partir dele, pelo que a contagem coincide).
                chunks = rag_corpus.chunk_corpus(rag_corpus.load_unified_corpus(), size=settings.chunk_chars,
                                                 overlap=settings.chunk_overlap)
            else:
                chunks = rag_corpus.chunk_corpus(rag_corpus.load_corpus(folder), size=settings.chunk_chars,
                                                 overlap=settings.chunk_overlap)
        cache.ensure_manifest(run_dir, build_manifest(args, settings, digests, folder, len(chunks), is_unified))
    print(f"[{run_id}] {len(df)} perguntas de '{settings.theme}' | {settings.to_dict()}")

    retrieval_path = run_dir / "retrieval.jsonl"
    if "retrieve" in stages:
        # O metadata "theme" no índice unificado usa a forma slugificada (ver
        # merge_all_corpora / build_unified_store); o filtro where exige igualdade
        # exata, pelo que tem de usar a mesma normalização.
        retriever = Retriever(store, settings.embed_model, settings.top_k, min_score=settings.min_score,
                              theme=rag_corpus.slugify(settings.theme) if is_unified else None)
        retrievals = retrieve_all(df, retriever, retrieval_path)
        table = retrieval_table(df, retrievals)
        out.mkdir(parents=True, exist_ok=True)
        table.to_csv(out / "recuperacao_por_pergunta.csv", index=False, encoding="utf-8")
        summary = retrieval_summary(table).round(3)
        summary.to_csv(out / "recuperacao_resumo.csv", index=False, encoding="utf-8")
        print("\n== Recuperação ==\n" + summary.to_string(index=False))
    if "generate" in stages:
        retrievals = cache.read_cache(retrieval_path)
        missing = df[~df["id"].isin(retrievals)]
        if not missing.empty:
            raise ValueError(f"Faltam {len(missing)} recuperações; execute 'retrieve' primeiro.")
        generate_rag(df, list(settings.models), retrievals, run_dir, prompt=settings.prompt)
    if "judge" in stages:
        judge(df, list(settings.models), settings.judge_model, run_dir=run_dir, allow_partial=args.allow_partial)
    if "score" in stages:
        score(df, list(settings.models), settings.judge_model, args.bert_model, run_dir=run_dir,
              allow_partial=args.allow_partial, batch_size=args.bert_batch_size, output_dir=out,
              scope=scope, num_layers=args.bert_num_layers)
    if "analyze" in stages:
        analyze(out, list(settings.models))
    if "compare" in stages:
        if not args.baseline.is_file():
            print(f"\nAviso: baseline inexistente ({args.baseline}); fase 'compare' ignorada.")
        else:
            table = export_comparison(args.baseline, out / "all_results.csv", out / "recuperacao_por_pergunta.csv", out)
            print("\n== RAG vs. baseline ==\n" + table.round(3).to_string(index=False))
    return out


def run_sweep(args, layers: list[dict]) -> None:
    if not args.sweep:
        raise ValueError("A fase sweep exige --sweep <ficheiro.json>.")
    spec = rag_settings.load_config_file(args.sweep)
    name = spec.get("name") or args.sweep.stem
    variants = rag_sweep.expand_sweep(spec, lower=layers[:1] if args.config else [], upper=layers[1:])
    stages = [s for s in ALL_STAGES if s != "compare"]
    print(f"Varrimento '{name}': {len(variants)} variantes -> " + ", ".join(v for v, _ in variants))
    rows, store_cache = [], {}
    for variant, settings in variants:
        run_id = f"{name}-{variant}"
        out = run_variant(args, settings, run_id, stages, store_cache, is_unified=args.unified)
        rows.extend(rag_sweep.summarize_variant(variant, settings, out))
    summary_path = args.output_dir.resolve() / "meta3" / f"{name}-resumo.csv"
    table = rag_sweep.write_summary(rows, summary_path)
    print(f"\n== Resumo do varrimento ({summary_path}) ==\n" + table.round(3).to_string(index=False))


def main(argv=None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.run_id and not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", args.run_id):
        parser.error("--run-id deve conter apenas letras, números, pontos, hífen ou sublinhado")
    if args.limit < 0:
        parser.error("--limit deve ser não negativo")
    if args.max_links < 0 or args.min_links < 1:
        parser.error("--max-links deve ser não negativo e --min-links pelo menos 1")
    try:
        layers = cli_layers(args)
        if args.stage == "sweep":
            run_sweep(args, layers)
            return
        if args.stage == "optimize":
            command = args.optimize_command or ("start" if args.execute else "plan")
            argv = [command]
            if args.config:
                argv += ["--config", str(args.config)]
            if args.campaign:
                argv += ["--campaign", args.campaign]
            argv += ["--train", str(args.train), "--test", str(args.test),
                     "--rag-dir", str(config.ROOT_DIR / "artifacts" / "rag"),
                     "--output-dir", str(args.output_dir)]
            if args.execute:
                argv.append("--execute")
            if args.background:
                argv.append("--background")
            if args.simulate:
                argv.append("--simulate")
            optimization_runtime.main(argv)
            return
        if args.stage == "integrate-bib":
            root = Path(__file__).resolve().parent.parent
            bib_path = root / "relatorio" / "rag.bib"
            out_base = root / "data" / "rag"
            stats = _build_from_bib(bib_path, out_base, dry_run=args.bib_dry_run)
            print(f"\n{'='*60}")
            print(f"STATS:")
            mapped = sorted(stats['mapped_themes']) if isinstance(stats.get('mapped_themes'), list) else []
            print(f"  Total entries:      {stats['entries_total']}")
            print(f"  Themes mapped:      {', '.join(mapped)}")
            print(f"  Wiki success:       {len(stats['wiki_success'])}")
            print(f"  Wiki fail:          {len(stats['wiki_fail'])}")
            print(f"  Web success:        {len(stats['web_success'])}")
            print(f"  Web fail:           {len(stats['web_fail'])}")
            print(f"  Book success:       {len(stats['book_success'])}")
            print(f"  Book fail:          {len(stats['book_fail'])}")
            print(f"  Skipped no-theme:   {len(stats['skipped_no_theme'])}")
            print(f"{'='*60}")
            return
        if args.stage == "integrate-and-index":
            root = Path(__file__).resolve().parent.parent
            bib_path = root / "relatorio" / "rag.bib"
            out_base = root / "data" / "rag"
            stats = _build_from_bib(bib_path, out_base, dry_run=False)
            print(f"\n{'='*60}")
            print(f"INTEGRATION STATS:")
            mapped = sorted(stats['mapped_themes']) if isinstance(stats.get('mapped_themes'), list) else []
            print(f"  Total entries:      {stats['entries_total']}")
            print(f"  Themes mapped:      {', '.join(mapped)}")
            print(f"  Wiki success:       {len(stats['wiki_success'])}")
            print(f"  Wiki fail:          {len(stats['wiki_fail'])}")
            print(f"  Web success:        {len(stats['web_success'])}")
            print(f"  Web fail:           {len(stats['web_fail'])}")
            print(f"  Book success:       {len(stats['book_success'])}")
            print(f"  Book fail:          {len(stats['book_fail'])}")
            print(f"  Skipped no-theme:   {len(stats['skipped_no_theme'])}")
            print(f"{'='*60}")
            # Build unified corpus and index
            print("\n[integrate-and-index] Building unified corpus and ChromaDB index...")
            rag_corpus.build_unified_corpus()
            # Use a dummy theme for settings since unified mode doesn't need a specific theme
            dummy_layers = layers + [{"theme": "ciberseguranca"}]
            unified_settings = rag_settings.build_settings(*dummy_layers)
            build_unified_store(unified_settings)
            print("[integrate-and-index] Done.")
            return
        if args.all_themes:
            if args.theme:
                parser.error("--all-themes e --theme são mutuamente exclusivos.")
            if args.stage == "corpus":
                for theme in dataset_themes(args):
                    print(f"\n==================== Corpus: {theme} ====================")
                    folder = rag_corpus.theme_dir(theme)
                    rag_corpus.build_corpus(theme, rag_corpus.read_seeds(args.seeds or folder / "seeds.txt"),
                                            folder, expand_links=args.expand_links, max_links=args.max_links,
                                            min_links=args.min_links)
                return
            # Auto-bootstrap: se o corpus unificado não existir, executa integrate-and-index do zero
            store_cache: dict = {}
            if not rag_corpus.unified_corpus_path().is_file():
                print("\n[RAG ALL] Corpus unificado não encontrado. A executar integração completa do rag.bib e construção do corpus/índice unificado...")
                root = Path(__file__).resolve().parent.parent
                bib_path = root / "relatorio" / "rag.bib"
                out_base = root / "data" / "rag"
                stats = _build_from_bib(bib_path, out_base, dry_run=False)
                print(f"[RAG ALL] Integração concluída: {stats['entries_total']} fontes processadas.")
                rag_corpus.build_unified_corpus()
                dummy_layers = layers + [{"theme": "ciberseguranca"}]
                unified_settings = rag_settings.build_settings(*dummy_layers)
                _store, _docs, _chunks = build_unified_store(unified_settings)
                # Põe o store no cache partilhado para o loop de temas não o reconstruir
                # (a reconstrução faria um novo PersistentClient + recarregamento HNSW).
                store_cache[("unified", tuple(sorted(unified_settings.index_params().items())),
                             unified_settings.store)] = (_store, _docs, _chunks)

            # Por omissão com --all-themes, usar corpus e índice unificado se não especificado o contrário
            if not args.unified and not any(l.get("unified") for l in layers):
                args = argparse.Namespace(**{**vars(args), "unified": True})
            stages = ALL_STAGES if args.stage == "all" else [args.stage]
            # Partilha o store unificado entre todos os temas (construído uma única vez
            # por processo): evita 23 aberturas de PersistentClient e, com elas, 23
            # recarregamentos HNSW que corrompem o índice entre processos.
            for theme in dataset_themes(args):
                theme_layers = layers + [{"theme": theme}]
                theme_settings = rag_settings.build_settings(*theme_layers)
                run_id = (f"{args.run_id}-{rag_corpus.slugify(theme)}" if args.run_id
                          else f"rag-unified-{theme_settings.fingerprint()}")
                print(f"\n==================== Tema: {theme} (Unificado) ====================")
                run_variant(args, theme_settings, run_id, stages, store_cache=store_cache,
                            is_unified=args.unified)
            return
        settings = rag_settings.build_settings(*layers)
        if args.stage == "corpus":
            folder = rag_corpus.theme_dir(settings.theme)
            rag_corpus.build_corpus(settings.theme, rag_corpus.read_seeds(args.seeds or folder / "seeds.txt"),
                                    folder, expand_links=args.expand_links, max_links=args.max_links,
                                    min_links=args.min_links)
            return
        if args.stage == "index-unified":
            rag_corpus.build_unified_corpus()
            unified_settings = rag_settings.build_settings(*layers)
            build_unified_store(unified_settings)
            return
        run_id = args.run_id or f"rag-{settings.fingerprint()}"
        stages = ALL_STAGES if args.stage == "all" else [args.stage]
        run_variant(args, settings, run_id, stages, is_unified=args.unified)
    except ValueError as error:
        parser.error(str(error))
