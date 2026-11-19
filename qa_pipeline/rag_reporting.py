"""Comparações entre runs e avaliação humana dos excertos recuperados."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from . import cache, config, stats
from .corpus import fingerprint, read_json, save_json


def summarize(result, out, source_hashes):
    """Compara cada condição com B0 para o mesmo modelo e as mesmas perguntas."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    rows, theme_rows = [], []
    rng = np.random.default_rng(config.SEED)
    parameters = [column for column in result if column.startswith("param_")]
    for model, model_rows in result.groupby("Modelo", sort=True):
        baseline = model_rows[model_rows["Run"] == "B0"].set_index("id").sort_index()
        if baseline.empty:
            raise ValueError("Incluir B0 para comparar as configurações do mesmo modelo.")
        for run, group in model_rows.groupby("Run", sort=True):
            current = group.set_index("id").sort_index()
            if set(current.index) != set(baseline.index):
                raise ValueError("As runs não avaliam exatamente as mesmas perguntas.")
            base = baseline.reindex(current.index)
            for metric in config.METRICS:
                pairs = pd.DataFrame({"current": current[metric], "baseline": base[metric]}).replace(
                    [np.inf, -np.inf], np.nan).dropna()
                mean, lower, upper = stats.bootstrap_mean(pairs["current"].to_numpy(), rng)
                delta, delta_lower, delta_upper = stats.bootstrap_mean(
                    (pairs["current"] - pairs["baseline"]).to_numpy(), rng)
                row = {"Run": run, "Modelo": model, "metrica": metric, "n": len(pairs),
                       "n_perguntas": len(current), "media": mean, "ic95_inferior": lower, "ic95_superior": upper,
                       "delta_B0": delta, "delta_ic95_inferior": delta_lower, "delta_ic95_superior": delta_upper,
                       "aviso": "n<30" if len(pairs) < 30 else ""}
                row.update({key: current.iloc[0][key] for key in parameters})
                rows.append(row)
                for theme, subgroup in current.groupby("Tema", sort=True):
                    subset = pairs.loc[pairs.index.isin(subgroup.index)]
                    theme_mean, theme_lower, theme_upper = stats.bootstrap_mean(subset["current"].to_numpy(), rng)
                    theme_rows.append({"Run": run, "Modelo": model, "Tema": theme, "metrica": metric,
                                       "n": len(subset), "media": theme_mean, "ic95_inferior": theme_lower,
                                       "ic95_superior": theme_upper, "aviso": "n<30" if len(subset) < 30 else ""})
    table = pd.DataFrame(rows)
    table.to_csv(out / "tabela_comparacao.csv", index=False)
    pd.DataFrame(theme_rows).to_csv(out / "tabela_temas.csv", index=False)
    timing = result.groupby(["Run", "Modelo"])[["generation_seconds", "retrieval_seconds", "context_chars",
                                                "prompt_eval_count", "eval_count", "used_chunks", "retrieval_cached"]].agg(["mean", "count"])
    timing.to_csv(out / "tabela_custos.csv")
    table[["Run", "Modelo", "metrica", "n", "media", "ic95_inferior", "ic95_superior", "delta_B0"]].to_latex(
        out / "tabela_comparacao.tex", index=False, escape=True, float_format="%.4f")
    save_json(out / "summary_manifest.json", {"sources": source_hashes, "bootstrap_samples": stats.BOOTSTRAP_SAMPLES,
                                              "seed": config.SEED, "pairing": "mesma pergunta e modelo, RAG menos B0"})
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    for metric in ("Judge", "BERTScore_F1"):
        pivot = table[table["metrica"] == metric].pivot(index="Run", columns="Modelo", values="media")
        if pivot.notna().any().any():
            pivot.plot.bar(figsize=(10, 5), ylabel=metric)
            plt.tight_layout()
            plt.savefig(out / f"fig_{metric}.png", dpi=150)
            plt.close()
    print(f"Tabelas CSV/LaTeX e gráficos guardados em {out}")
    print("Latência de recuperação inclui o efeito das caches; consultar retrieval_cached na tabela de custos.")


ANNOTATION_COLUMNS = ["question_id", "chunk_id", "Tema", "Pergunta", "text", "sources", "relevance"]


def export_retrieval(args, suite, frame):
    from . import cli, experiments
    if args.split != "train" or args.profile == "pilot":
        raise ValueError("A anotação de recuperação usa duas perguntas por tema do treino completo.")
    prepared = experiments.read_preparation(args, suite)
    sample = experiments.sample_themes(frame, 2)
    pool, rankings, sources = {}, [], {}
    for entry, models in experiments.jobs(args, suite):
        if entry["method"] == "none":
            continue
        directory = experiments.suite_dir(args, suite) / f"train-{entry['id']}"
        manifest_path = directory / "manifest.json"
        manifest = read_json(manifest_path)
        parsed = cli.build_parser().parse_args(experiments.pipeline_args(args, suite, frame, entry, models, prepared))
        expected_digests = {name: prepared["model_digests"][name] for name in models + [suite["judge_model"]]}
        if manifest != cli.build_manifest(parsed, expected_digests, frame):
            raise ValueError("Manifesto da recuperação incompatível.")
        path = cache.preds_path(models[0], directory)
        predictions = cache.read_cache(path)
        sources[str(path)] = cache.digest_file(path)
        for _, row in sample.iterrows():
            prediction = predictions[row["id"]]
            cache.validate_prediction(prediction, row["Pergunta"], row["id"])
            hits = prediction["retrieved"]
            rankings.append({"Run": entry["id"], "question_id": row["id"], "k": entry["top_k"],
                             "chunks": [hit["id"] for hit in hits]})
            for hit in hits:
                key = (row["id"], hit["id"])
                source_urls = {p["location"] for p in hit["provenance"]}
                if key in pool:
                    source_urls.update(pool[key]["sources"].split(" | "))
                pool[key] = {"question_id": row["id"], "chunk_id": hit["id"], "Tema": row["Tema"],
                             "Pergunta": row["Pergunta"], "text": hit["text"],
                             "sources": " | ".join(sorted(source_urls)), "relevance": ""}
    if not rankings:
        raise ValueError("Selecionar pelo menos uma configuração RAG.")
    annotations = pd.DataFrame([pool[key] for key in sorted(pool)], columns=ANNOTATION_COLUMNS)
    out = experiments.suite_dir(args, suite) / "retrieval_evaluation"
    value = {"preparation_sha256": fingerprint(prepared), "rankings": rankings, "prediction_hashes": sources,
             "pool_sha256": fingerprint(annotations.drop(columns="relevance").to_dict("records")),
             "sample_ids": sample["id"].tolist()}
    metadata_path, annotation_path = out / "pool.json", out / "annotations.csv"
    if metadata_path.exists():
        if read_json(metadata_path) != value:
            raise ValueError("Já existe uma amostra diferente; não sobrescrever anotações humanas.")
        print(f"Amostra já exportada: {annotation_path}; anotações preservadas.")
        return
    if annotation_path.exists():
        raise ValueError("Ficheiro de anotações preexistente sem proveniência; preservar e resolver manualmente.")
    out.mkdir(parents=True, exist_ok=True)
    annotations.to_csv(annotation_path, index=False)
    save_json(metadata_path, value)
    print(f"Anotar relevance com 1 (evidência relevante) ou 0 (irrelevante): {annotation_path}")
    print("Avaliação por excerto: não usar apenas a presença literal da resposta de referência.")


def retrieval_metrics(annotations, metadata):
    if annotations.duplicated(["question_id", "chunk_id"]).any():
        raise ValueError("Anotações duplicadas.")
    if fingerprint(annotations.drop(columns="relevance").to_dict("records")) != metadata["pool_sha256"]:
        raise ValueError("A amostra foi alterada; só editar a coluna relevance.")
    values = pd.to_numeric(annotations["relevance"], errors="coerce")
    if not values.isin([0, 1]).all():
        raise ValueError("Recuperação não avaliada: preencher todos os top-k com 0 ou 1.")
    labels = dict(zip(zip(annotations["question_id"], annotations["chunk_id"]), values, strict=True))
    rows = []
    for ranking in metadata["rankings"]:
        relevance = [labels[(ranking["question_id"], identifier)] for identifier in ranking["chunks"]]
        reciprocal = next((1.0 / rank for rank, value in enumerate(relevance, 1) if value == 1), 0.0)
        rows.append({"Run": ranking["Run"], "question_id": ranking["question_id"], "k": ranking["k"],
                     "retrieved": len(relevance), "Precision_at_k": sum(relevance) / ranking["k"], "MRR_at_k": reciprocal})
    return pd.DataFrame(rows)


def score_retrieval(args, suite):
    from . import experiments
    prepared = experiments.read_preparation(args, suite)
    out = experiments.suite_dir(args, suite) / "retrieval_evaluation"
    metadata = read_json(out / "pool.json")
    if metadata["preparation_sha256"] != fingerprint(prepared):
        raise ValueError("A anotação pertence a outra preparação.")
    for path, digest in metadata["prediction_hashes"].items():
        if cache.digest_file(Path(path)) != digest:
            raise ValueError("As previsões foram alteradas após exportar a amostra.")
    annotations = pd.read_csv(out / "annotations.csv", dtype=str, keep_default_na=False)
    try:
        result = retrieval_metrics(annotations, metadata)
    except ValueError as exc:
        if "não avaliada" in str(exc):
            print(str(exc))
            return
        raise
    result.to_csv(out / "tabela_recuperacao_detalhe.csv", index=False)
    result.groupby("Run").agg(n=("question_id", "count"), k=("k", "first"),
                               Precision_at_k=("Precision_at_k", "mean"), MRR_at_k=("MRR_at_k", "mean")).to_csv(
                                   out / "tabela_recuperacao.csv")
    print("Precisão@k e MRR@k calculados na amostra anotada; Recall global não é estimado.")
