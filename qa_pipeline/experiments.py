"""Orquestração explícita das experiências RAG, sem executar modelos no plano."""
from __future__ import annotations

import argparse
import re
import time
from pathlib import Path

import pandas as pd

from . import cache, cli, config, data, llm
from .corpus import fingerprint, ingest, load_catalog, load_corpus, read_json, save_json
from .rag_index import build_index, load_index_manifest

DEFAULT_SUITE = config.ROOT_DIR / "configs" / "rag_experiments.json"


def load_suite(path, name=None):
    suite = read_json(path)
    if suite.get("version") != 1:
        raise ValueError("Versão da suite não suportada.")
    if name:
        suite["suite"] = name
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", suite.get("suite", "")):
        raise ValueError("Nome de suite inválido.")
    if (suite.get("seed") != config.SEED or suite.get("temperature") != config.TEMPERATURE
            or suite.get("max_output_tokens") != config.GEN_MAX_TOKENS):
        raise ValueError("Esta bateria fixa seed=42, temperatura=0 e saída=120; não alterar silenciosamente.")
    if (not suite.get("models") or len(set(suite["models"])) != len(suite["models"])
            or suite["judge_model"] in suite["models"] or suite["num_ctx"] < 256):
        raise ValueError("Modelos, juiz ou janela inválidos.")
    parameters = {"method", "top_k", "chunk_words", "overlap_words", "context_chars", "sources"}
    if set(suite["defaults"]) != parameters:
        raise ValueError("Defaults incompletos ou com parâmetros desconhecidos.")
    experiments = []
    seen = set()
    for item in suite["experiments"]:
        if set(item) - parameters - {"id", "description", "extended"}:
            raise ValueError("Parâmetro de experiência desconhecido; não será ignorado.")
        entry = {**suite["defaults"], **item}
        if not re.fullmatch(r"[A-Za-z0-9_-]+", entry["id"]) or entry["id"] in seen:
            raise ValueError("Identificador de experiência inválido ou repetido.")
        seen.add(entry["id"])
        if (entry["method"] not in {"none", "dense", "tfidf", "hybrid"}
                or entry["top_k"] < 1 or entry["context_chars"] < 1
                or not 0 <= entry["overlap_words"] < entry["chunk_words"]
                or entry["sources"] not in {"all", "wikipedia"}):
            raise ValueError(f"Parâmetros inválidos em {entry['id']}.")
        experiments.append(entry)
    if [e["id"] for e in experiments if e["method"] == "none"] != ["B0"]:
        raise ValueError("A suite exige exatamente a baseline B0, method=none.")
    suite["experiments"] = experiments
    return suite


def sample_themes(frame, count, seed=42):
    return pd.concat([group.sort_values("id").sample(n=min(count, len(group)), random_state=seed)
                      for _, group in frame.groupby("Tema", sort=True)]).sort_values("id")


def frames(args):
    both = data.load_data(args.train, args.test, "both")
    train = both[both["split"] == "train"]
    test = both[both["split"] == "test"]
    duplicated = set(train["Pergunta"].str.casefold()) & set(test["Pergunta"].str.casefold())
    if duplicated:
        print(f"Aviso: {len(duplicated)} perguntas iguais entre treino e teste; interpretar a avaliação com cautela.")
    frame = train if args.split == "train" else test
    if args.profile == "pilot":
        if args.split != "train":
            raise ValueError("O piloto usa apenas perguntas de treino.")
        frame = sample_themes(frame, 1)
    return frame.sort_values("id"), sorted(both["Tema"].unique())


def phase_name(args):
    return "pilot" if args.profile == "pilot" else args.split


def suite_dir(args, suite):
    return args.output_dir.resolve() / "rag" / suite["suite"]


def source_path(args, suite):
    return (args.config.resolve().parent / suite["sources"]).resolve()


def suite_identity(args, suite):
    modules = ["experiments.py", "rag_reporting.py", "corpus.py", "rag_index.py", "retrieval.py",
               "generation.py", "cli.py", "cache.py", "llm.py", "prompts.py", "scoring.py", "metrics.py",
               "judge.py", "data.py", "config.py", "analysis.py", "stats.py"]
    return {"suite": suite, "sources_sha256": cache.digest_file(source_path(args, suite)),
            "train_sha256": cache.digest_file(args.train), "test_sha256": cache.digest_file(args.test),
            "code": {name: cache.digest_file(Path(__file__).parent / name) for name in modules},
            "versions": cli._versions()}


def layout_key(experiment):
    return f"{experiment['chunk_words']}-{experiment['overlap_words']}-{experiment['sources']}"


def selected_configs(args, suite):
    candidates = suite["experiments"]
    if args.configs:
        if len(set(args.configs)) != len(args.configs) or not set(args.configs) <= {e["id"] for e in candidates}:
            raise ValueError("Configurações desconhecidas ou repetidas.")
        candidates = [e for e in candidates if e["id"] in args.configs]
    elif args.profile == "pilot":
        candidates = [e for e in candidates if e["id"] in {"B0", "R0"}]
    elif args.profile == "core":
        candidates = [e for e in candidates if not e.get("extended")]
    return candidates


def read_preparation(args, suite):
    out = suite_dir(args, suite)
    prepared = read_json(out / "preparation.json")
    if prepared["identity"] != suite_identity(args, suite):
        raise ValueError("Suite alterada desde prepare; escolher outro --suite.")
    corpus = load_corpus(prepared["corpus_path"])
    if corpus["sha256"] != prepared["corpus_sha256"]:
        raise ValueError("Corpus alterado desde a preparação.")
    for entry in prepared["indexes"].values():
        if fingerprint(load_index_manifest(entry["path"])) != entry["sha256"]:
            raise ValueError("Índice alterado desde a preparação.")
    return prepared


def read_selection(args, suite):
    prepared = read_preparation(args, suite)
    selection = read_json(suite_dir(args, suite) / "selection.json")
    if selection["preparation_sha256"] != fingerprint(prepared):
        raise ValueError("A seleção não corresponde à preparação congelada.")
    for name, digest in selection["training_results"].items():
        if cache.digest_file(suite_dir(args, suite) / name) != digest:
            raise ValueError("Resultados de treino alterados após a seleção.")
    return selection


def jobs(args, suite):
    if args.split == "test":
        if args.configs or args.profile == "pilot":
            raise ValueError("O teste usa exclusivamente B0 e a seleção congelada; não aceita --configs.")
        selection = read_selection(args, suite)
        return [(entry, [m for m in suite["models"] if entry["id"] in {"B0", selection["winners"][m]}])
                for entry in suite["experiments"]
                if entry["id"] == "B0" or entry["id"] in selection["winners"].values()]
    return [(entry, suite["models"]) for entry in selected_configs(args, suite)]


def print_plan(args, suite, frame, themes):
    catalog = load_catalog(source_path(args, suite))
    missing = set(themes) - {theme for source in catalog["sources"] for theme in source["themes"]}
    if missing:
        raise ValueError(f"Catálogo sem entradas para: {sorted(missing)}")
    work = jobs(args, suite)
    count = sum(len(models) for _, models in work) * len(frame)
    print(f"Suite: {suite['suite']} | fase: {phase_name(args)} | {len(frame)} perguntas | {len(themes)} temas")
    print(f"Catálogo: {len(catalog['sources'])} fontes configuradas; cobertura efetiva só após prepare.")
    for entry, models in work:
        print(f"{entry['id']}: {entry['method']} | k={entry['top_k']} | palavras={entry['chunk_words']} "
              f"| overlap={entry['overlap_words']} | caracteres={entry['context_chars']} | {', '.join(models)}")
    print(f"Limite inicial: {count} gerações + {count} julgamentos, sem contar retentativas.")
    print("Caches e abstenções sem contexto reduzem chamadas. Embeddings e BERTScore são custos adicionais.")
    print("Plano apenas: não foram descarregados documentos nem chamados modelos.")
    return work


def prepare(args, suite, themes):
    """Prepara corpus e índices, apresentando progresso de cada fase."""
    out = suite_dir(args, suite)

    print("\\n========== PREPARAÇÃO RAG ==========", flush=True)
    print(f"Suite: {suite['suite']}", flush=True)
    print(f"Temas a cobrir: {len(themes)}", flush=True)

    if (out / "preparation.json").exists():
        print("[1/5] A verificar preparação existente...", flush=True)
        read_preparation(args, suite)
        print(f"Preparação existente e compatível: {out}", flush=True)
        return

    print("[1/5] A calcular identidade da experiência...", flush=True)
    identity = suite_identity(args, suite)

    required_models = suite["models"] + [suite["judge_model"], suite["embedding_model"]]
    print(f"[2/5] A verificar modelos no Ollama: {', '.join(required_models)}", flush=True)
    digests = llm.model_digests(required_models)
    print(f"[OK] {len(digests)} modelos verificados.", flush=True)

    print("[3/5] A recolher e validar documentos externos...", flush=True)
    corpus_path = ingest(source_path(args, suite), args.rag_dir / "corpora", themes)
    print(f"[OK] Corpus guardado em: {corpus_path}", flush=True)

    print("[4/5] A validar completude do corpus...", flush=True)
    corpus = load_corpus(corpus_path)
    print(f"[OK] {len(corpus['documents'])} documentos; cobertura completa.", flush=True)

    indexes = {}
    # Preparar também as ablações opcionais evita alterar a preparação após congelar resultados.
    entries = []
    seen_layouts = set()
    for entry in suite["experiments"]:
        key = layout_key(entry)
        if entry["method"] != "none" and key not in seen_layouts:
            entries.append((entry, key))
            seen_layouts.add(key)

    total = len(entries)
    print(f"[5/5] A construir {total} índices documentais...", flush=True)

    for position, (entry, key) in enumerate(entries, start=1):
        print(
            f"\\n[ÍNDICE {position}/{total}] Configuração {entry['id']} | "
            f"chunks={entry['chunk_words']} | overlap={entry['overlap_words']} | "
            f"fontes={entry['sources']} | embeddings={suite['embedding_model']}",
            flush=True
        )
        started = time.perf_counter()
        path = build_index(
            corpus_path, args.rag_dir / "indexes", entry["chunk_words"],
            entry["overlap_words"], entry["sources"], suite["embedding_model"]
        )
        index = load_index_manifest(path)
        if index["embedding_digest"] != digests[suite["embedding_model"]]:
            raise ValueError("O modelo de embeddings mudou durante a preparação.")
        indexes[key] = {"path": str(path.resolve()), "sha256": fingerprint(index)}
        elapsed = time.perf_counter() - started
        print(
            f"[OK] Índice {entry['id']} concluído: {index['count']} chunks "
            f"em {elapsed:.1f}s.",
            flush=True
        )

    print("[FINAL] A guardar manifesto da preparação...", flush=True)
    save_json(
        out / "preparation.json",
        {
            "identity": identity,
            "corpus_path": str(corpus_path.resolve()),
            "corpus_sha256": corpus["sha256"],
            "indexes": indexes,
            "model_digests": digests
        }
    )
    print("\\n========== PREPARAÇÃO CONCLUÍDA ==========", flush=True)
    print(f"Documentos: {len(corpus['documents'])}", flush=True)
    print(f"Índices: {len(indexes)}", flush=True)
    print(f"Manifesto: {out / 'preparation.json'}", flush=True)


def pipeline_args(args, suite, frame, entry, models, prepared):
    run_id = f"{phase_name(args)}-{entry['id']}"
    argv = [args.stage, "--suite", suite["suite"], "--run-id", run_id,
            "--output-dir", str(args.output_dir), "--split", args.split,
            "--train", str(args.train), "--test", str(args.test),
            "--judge-model", suite["judge_model"], "--bert-model", suite["bert_model"],
            "--num-ctx", str(suite["num_ctx"]), "--rag-corpus", prepared["corpus_path"],
            "--models", *models, "--question-ids", *frame["id"].tolist()]
    if entry["method"] != "none":
        argv += ["--rag", "--rag-index", prepared["indexes"][layout_key(entry)]["path"],
                 "--rag-method", entry["method"], "--rag-top-k", str(entry["top_k"]),
                 "--rag-context-chars", str(entry["context_chars"])]
    return argv


def run(args, suite, frame):
    print("\\n========== EXECUÇÃO DAS EXPERIÊNCIAS ==========", flush=True)
    print(f"Fase: {phase_name(args)} | etapa: {args.stage} | perguntas: {len(frame)}", flush=True)
    prepared = read_preparation(args, suite)
    if args.stage in {"all", "generate", "judge"}:
        print("[RUN] A confirmar versões dos modelos no Ollama...", flush=True)
        if llm.model_digests(list(prepared["model_digests"])) != prepared["model_digests"]:
            raise ValueError("Os modelos mudaram desde prepare; criar outra --suite.")
    selected_jobs = jobs(args, suite)
    print(f"[RUN] Experiências/configurações a executar: {len(selected_jobs)}", flush=True)
    for position, (entry, models) in enumerate(selected_jobs, start=1):
        print(
            f"\\n[EXPERIÊNCIA {position}/{len(selected_jobs)}] {entry['id']} "
            f"| modelos: {', '.join(models)}",
            flush=True
        )
        cli.main(pipeline_args(args, suite, frame, entry, models, prepared))
        print(f"[OK] Experiência {entry['id']} terminada.", flush=True)
    print("\\n========== EXECUÇÃO CONCLUÍDA ==========", flush=True)


def collect_results(args, suite, frame):
    """Só aceita resultados completos com proveniência e previsões verificáveis."""
    prepared = read_preparation(args, suite)
    all_rows, paths = [], {}
    for entry, models in jobs(args, suite):
        directory = suite_dir(args, suite) / f"{phase_name(args)}-{entry['id']}"
        manifest = read_json(directory / "manifest.json")
        parsed = cli.build_parser().parse_args(pipeline_args(args, suite, frame, entry, models, prepared))
        expected_digests = {name: prepared["model_digests"][name] for name in models + [suite["judge_model"]]}
        if manifest != cli.build_manifest(parsed, expected_digests, frame):
            raise ValueError(f"Manifesto incompatível em {directory}.")
        path = directory / "analises" / f"{args.split}_todas_completa" / "all_results.csv"
        result = pd.read_csv(path, dtype=str, keep_default_na=False)
        expected = {(identifier, model) for identifier in frame["id"] for model in models}
        if (result.duplicated(["id", "Modelo"]).any() or set(zip(result["id"], result["Modelo"])) != expected
                or not result["Estado_experiencia"].eq("completa").all()):
            raise ValueError(f"Resultados parciais ou incompatíveis: {path}")
        result[config.METRICS] = result[config.METRICS].apply(pd.to_numeric, errors="coerce")
        questions = frame.set_index("id")
        for model in models:
            predictions = cache.read_cache(cache.preds_path(model, directory))
            verdicts = cache.read_cache(cache.judge_path(model, suite["judge_model"], directory))
            for index, row in result[result["Modelo"] == model].iterrows():
                original = questions.loc[row["id"]]
                prediction = predictions[row["id"]]
                cache.validate_prediction(prediction, original["Pergunta"], row["id"])
                cache.validate_judgement(verdicts[row["id"]], prediction["pred"], row["id"])
                if (row["Pred"] != prediction["pred"] or row["Gold"] != original["Resposta"]
                        or any(row[key] != original[key] for key in ("Pergunta", "Tema", "split", "Metodo", "Autor"))):
                    raise ValueError("CSV de resultados não corresponde aos dados/previsões.")
                verdict = verdicts[row["id"]]["judge"]
                if (verdict is None and not pd.isna(row["Judge"])) or (verdict is not None and row["Judge"] != verdict):
                    raise ValueError("Judge no CSV não corresponde ao veredito guardado.")
                for key in ("generation_seconds", "retrieval_seconds", "context_chars", "prompt_eval_count", "eval_count"):
                    result.loc[index, key] = prediction.get(key, float("nan"))
                result.loc[index, "used_chunks"] = len(prediction.get("used_context", []))
                result.loc[index, "retrieval_cached"] = bool(prediction.get("retrieval_cached", False))
        for key in ("method", "top_k", "chunk_words", "overlap_words", "context_chars", "sources"):
            result[f"param_{key}"] = entry[key] if entry["method"] != "none" else ("none" if key == "method" else "")
        result["Run"] = entry["id"]
        all_rows.append(result)
        paths[str(path.relative_to(suite_dir(args, suite)))] = cache.digest_file(path)
    return pd.concat(all_rows, ignore_index=True), paths


def select(args, suite, frame):
    if args.split != "train" or args.profile == "pilot" or args.configs:
        raise ValueError("Selecionar exige treino completo do perfil core/extended, sem --configs.")
    result, paths = collect_results(args, suite, frame)
    winners, valid_ids = {}, {}
    for model, group in result.groupby("Modelo"):
        valid = group.dropna(subset=["Judge", "BERTScore_F1"])
        counts = valid.groupby("id")["Run"].nunique()
        identifiers = sorted(counts[counts == group["Run"].nunique()].index)
        if not identifiers:
            raise ValueError("Sem perguntas com Judge/BERTScore válidos em todos os candidatos.")
        valid_ids[model] = identifiers
        ranking = group[(group["Run"] != "B0") & group["id"].isin(identifiers)].groupby("Run")[["Judge", "BERTScore_F1"]].mean().reset_index()
        winners[model] = ranking.sort_values(["Judge", "BERTScore_F1", "Run"], ascending=[False, False, True]).iloc[0]["Run"]
        if len(identifiers) < len(frame):
            print(f"Aviso: seleção de {model} usa {len(identifiers)}/{len(frame)} perguntas válidas comuns.")
    value = {"preparation_sha256": fingerprint(read_preparation(args, suite)), "profile": args.profile,
             "winners": winners, "valid_question_ids": valid_ids, "training_results": paths,
             "rule": "Judge médio; desempate BERTScore médio e ID crescente"}
    path = suite_dir(args, suite) / "selection.json"
    if path.exists() and read_json(path) != value:
        raise ValueError("A seleção já está congelada; criar outra suite para uma nova seleção.")
    save_json(path, value)
    print(f"Seleção congelada: {winners}")


def build_parser():
    parser = argparse.ArgumentParser(description="Experiências RAG externas; plan não faz chamadas de rede.")
    parser.add_argument("command", choices=["plan", "prepare", "run", "summarize", "select", "export-retrieval", "score-retrieval"])
    parser.add_argument("--config", type=Path, default=DEFAULT_SUITE)
    parser.add_argument("--suite", help="novo nome para isolar outra bateria")
    parser.add_argument("--profile", choices=["pilot", "core", "extended"], default="core")
    parser.add_argument("--split", choices=["train", "test"], default="train")
    parser.add_argument("--configs", nargs="+")
    parser.add_argument("--stage", choices=cli.STAGES + ["all"], default="all")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--train", type=Path, default=config.TRAIN_PATH)
    parser.add_argument("--test", type=Path, default=config.TEST_PATH)
    parser.add_argument("--output-dir", type=Path, default=config.RESULTS_DIR)
    parser.add_argument("--rag-dir", type=Path, default=config.DATA_DIR / "rag")
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    suite = load_suite(args.config, args.suite)
    frame, themes = frames(args)
    if args.command == "plan" or (args.command == "run" and not args.execute):
        print_plan(args, suite, frame, themes)
    elif args.command == "prepare":
        prepare(args, suite, themes)
    elif args.command == "run":
        run(args, suite, frame)
    elif args.command == "select":
        select(args, suite, frame)
    else:
        from . import rag_reporting
        if args.command == "summarize":
            result, paths = collect_results(args, suite, frame)
            rag_reporting.summarize(result, suite_dir(args, suite) / "summaries" / phase_name(args), paths)
        elif args.command == "export-retrieval":
            rag_reporting.export_retrieval(args, suite, frame)
        else:
            rag_reporting.score_retrieval(args, suite)
