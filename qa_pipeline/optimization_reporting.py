"""Exports separados por fidelidade, custos e anotação humana sem conclusões automáticas."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from . import cache, config, rag_reporting, stats
from .corpus import fingerprint, read_json, save_json
from .optimization import candidate_id, candidates, doe_design, rank_results


def source_exports(directory, collection):
    out = Path(directory) / "exports"
    out.mkdir(exist_ok=True)
    sources = {p["id"]: p for doc in collection["documents"] for p in doc["provenance"] if "id" in p}
    pd.DataFrame(list(sources.values())).to_csv(out / "tabela_fontes.csv", index=False)
    coverage = pd.DataFrame(collection["coverage"])
    coverage.to_csv(out / "tabela_cobertura.csv", index=False)
    coverage.to_latex(out / "tabela_cobertura.tex", index=False, escape=True)
    def escape(value):
        return str(value).translate(str.maketrans({"&": r"\&", "%": r"\%", "#": r"\#", "_": r"\_", "{": r"\{", "}": r"\}"}))
    entries = []
    for identifier, source in sorted(sources.items()):
        entries.append("@online{fonte-" + identifier + ",\n  title = {" + escape(source["title"]) +
                       "},\n  url = {" + source["location"] + "},\n  urldate = {" + source["retrieved_at"][:10] + "}\n}\n")
    (out / "fontes.bib").write_text("\n".join(entries), encoding="utf-8")
    (out / "fontes_citacoes.tex").write_text("\\nocite{" + ",".join("fonte-" + key for key in sorted(sources)) + "}\n", encoding="utf-8")
    if not coverage.empty:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        ax = coverage.set_index("Tema")[["documentos", "dominios"]].plot.barh(figsize=(9, 8))
        ax.set_xlabel("Cobertura documental recolhida; não implica relevância humana")
        plt.tight_layout()
        plt.savefig(out / "fig_cobertura.png", dpi=150)
        plt.close()


def read_result(directory, result, campaign):
    path = directory / result["csv"]
    if cache.digest_file(path) != result["csv_sha256"]:
        raise ValueError("CSV alterado: " + str(path))
    phase = read_json(path.parent / "manifest.json")
    if phase["campaign_sha256"] != fingerprint(campaign) or phase["question_ids"] != result["question_ids"]:
        raise ValueError("Manifesto de fase incompatível.")
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    if sorted(frame["id"]) != sorted(result["question_ids"]) or frame["id"].duplicated().any():
        raise ValueError("Perguntas da tabela incompatíveis.")
    numeric = config.METRICS + [c for c in frame if c.endswith("seconds") or c in
                              {"context_chars", "prompt_eval_count", "eval_count", "used_chunks"}]
    for column in numeric:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    for column in ("retrieval_cached", "inference_cached"):
        frame[column] = frame[column].eq("True").astype(int)
    if result["eligible"] and not np.isfinite(frame[config.METRICS].to_numpy()).all():
        raise ValueError("Avaliação declarada elegível com métricas inválidas.")
    return frame


def grouped_comparisons(frame, out):
    rng = np.random.default_rng(config.SEED)
    rows = []
    for dimension in ("Tema", "Autor", "Metodo"):
        for (model, group_name), group in frame.groupby(["Modelo", dimension], sort=True):
            baseline = group[group["Run"] == "B0"].set_index("id")
            for run, current in group.groupby("Run", sort=True):
                current = current.set_index("id").sort_index()
                base = baseline.reindex(current.index)
                for metric in config.METRICS:
                    values = current[metric].to_numpy(dtype=float)
                    delta, lower, upper = stats.bootstrap_mean(values - base[metric].to_numpy(dtype=float), rng)
                    rows.append({"dimensao": dimension, "grupo": group_name, "Modelo": model,
                                 "Run": run, "metrica": metric, "n": len(values), "media": values.mean(),
                                 "delta_B0": delta, "delta_ic95_inferior": lower, "delta_ic95_superior": upper,
                                 "aviso": "n<30" if len(values) < 30 else ""})
    pd.DataFrame(rows).to_csv(out / "tabela_grupos.csv", index=False)


def retrieval_export(directory, store, campaign, selection):
    settings = campaign["identity"]["settings"]
    ids = campaign["samples"]["screen"]
    pool, rankings = {}, []
    for model in settings["models"]:
        params_by_id = {candidate_id(settings["reference"]): settings["reference"],
                        selection["winners"][model]["candidate"]: selection["winners"][model]["params"]}
        for identifier, params in params_by_id.items():
            folder = directory / "candidates" / cache._model_name(model) / identifier / "train"
            predictions = cache.read_cache(cache.preds_path(model, folder), store)
            result = store.get("evaluations", fingerprint([model, params, "full"]))
            frame = read_result(directory, result, campaign).set_index("id")
            for question_id in ids:
                prediction = predictions[question_id]
                row = frame.loc[question_id]
                cache.validate_prediction(prediction, row["Pergunta"], question_id)
                hits = prediction["retrieved"]
                rankings.append({"Run": model + " / " + identifier, "question_id": question_id,
                                 "k": params["top_k"], "chunks": [hit["id"] for hit in hits]})
                for hit in hits:
                    key = (question_id, hit["id"])
                    sources = {p["location"] for p in hit["provenance"]}
                    if key in pool:
                        sources.update(pool[key]["sources"].split(" | "))
                    pool[key] = {"question_id": question_id, "chunk_id": hit["id"], "Tema": row["Tema"],
                                 "Pergunta": row["Pergunta"], "text": hit["text"],
                                 "sources": " | ".join(sorted(sources)), "relevance": ""}
    annotations = pd.DataFrame([pool[key] for key in sorted(pool)], columns=rag_reporting.ANNOTATION_COLUMNS)
    metadata = {"campaign_sha256": fingerprint(campaign), "rankings": rankings, "sample_ids": ids,
                "pool_sha256": fingerprint(annotations.drop(columns="relevance").to_dict("records"))}
    out = directory / "retrieval_evaluation"
    out.mkdir(exist_ok=True)
    if (out / "pool.json").exists():
        if read_json(out / "pool.json") != metadata:
            raise ValueError("Amostra alterada; não sobrescrever anotações humanas.")
    elif (out / "annotations.csv").exists():
        raise ValueError("Anotações preexistentes sem manifesto; preservadas.")
    else:
        annotations.to_csv(out / "annotations.csv", index=False)
        save_json(out / "pool.json", metadata)
    annotated = pd.read_csv(out / "annotations.csv", dtype=str, keep_default_na=False)
    try:
        scores = rag_reporting.retrieval_metrics(annotated, metadata)
    except ValueError as exc:
        if "não avaliada" not in str(exc):
            raise
        save_json(out / "status.json", {"status": "pendente", "reason": str(exc)})
        return
    scores.to_csv(out / "tabela_recuperacao_detalhe.csv", index=False)
    scores.groupby("Run").agg(n=("question_id", "count"), k=("k", "first"),
                              Precision_at_k=("Precision_at_k", "mean"), MRR_at_k=("MRR_at_k", "mean")).to_csv(
                                  out / "tabela_recuperacao.csv")
    save_json(out / "status.json", {"status": "anotação completa", "n": len(annotated)})


def summarize(directory, store, final=False):
    directory = Path(directory)
    campaign = read_json(directory / "campaign.json")
    settings = campaign["identity"]["settings"]
    results = sorted(store.records("evaluations").values(), key=lambda r: (r["completed_at"], r["model"], r["candidate"]))
    out = directory / "exports"
    out.mkdir(exist_ok=True)
    rows, frames = [], {}
    for result in results:
        frame = read_result(directory, result, campaign)
        frames[(result["model"], result["candidate"], result["fidelity"])] = frame
        rows.append({"Modelo": result["model"], "Run": result["candidate"], "fase": result["fidelity"],
                     "estado": "completo" if result["eligible"] else "falhado", "n": result["n"],
                     "elapsed_seconds": result["elapsed_seconds"], "completed_at": result["completed_at"],
                     **result["metrics"], **{"n_" + k: v for k, v in result["valid_counts"].items()},
                     **{"param_" + k: v for k, v in result["params"].items()}, "motivo": result["reason"]})
    table = pd.DataFrame(rows)
    table.to_csv(out / "tabela_avaliacoes.csv", index=False)
    for fidelity in ("screen", "full"):
        ranking = []
        for model in settings["models"]:
            ranked = rank_results([r for r in results if r["model"] == model and r["fidelity"] == fidelity])
            ranking.extend({"Modelo": model, "posicao": i, "Run": r["candidate"], **r["metrics"], **r["params"]}
                           for i, r in enumerate(ranked, 1))
        pd.DataFrame(ranking).to_csv(out / f"ranking_{fidelity}.csv", index=False)
    inventory = []
    for model in settings["models"]:
        for params in candidates(settings):
            identifier = candidate_id(params)
            entry = {"Modelo": model, "Run": identifier, **params}
            for fidelity in ("screen", "full"):
                result = next((r for r in results if (r["model"], r["candidate"], r["fidelity"]) == (model, identifier, fidelity)), None)
                manifest = directory / "candidates" / cache._model_name(model) / identifier / "train" / fidelity / "manifest.json"
                entry[fidelity] = ("completo" if result["eligible"] else "falhado") if result else (
                    "provisório" if manifest.exists() else "não avaliado")
            inventory.append(entry)
    pd.DataFrame(inventory).to_csv(out / "tabela_candidatos.csv", index=False)
    design = doe_design(settings)
    pd.DataFrame([{"ordem": i, "Run": r["id"], "origem": r["origin"], **r["params"], **r["signs"]}
                  for i, r in enumerate(design, 1)]).to_csv(out / "tabela_doe.csv", index=False)
    effects = []
    for model in settings["models"]:
        for method in settings["space"]["method"]:
            points = [r for r in design if r["origin"] == "DOE" and r["params"]["method"] == method]
            values = {r["candidate"]: r for r in results if r["model"] == model and r["fidelity"] == "screen" and r["eligible"]}
            if len(points) != 8 or not all(p["id"] in values for p in points):
                continue
            for term in ("A", "B", "C", "D", "AB=CD", "AC=BD", "AD=BC"):
                for metric in config.METRICS:
                    effect = sum(np.prod([p["signs"][s] for s in term.split("=")[0]]) * values[p["id"]]["metrics"][metric]
                                 for p in points) / 4
                    effects.append({"Modelo": model, "method": method, "termo": term, "metrica": metric,
                                    "efeito_exploratorio": effect, "aviso": "I=ABCD; efeitos confundidos, sem teste causal"})
    effects_table = pd.DataFrame(effects, columns=["Modelo", "method", "termo", "metrica", "efeito_exploratorio", "aviso"])
    effects_table.to_csv(out / "tabela_efeitos.csv", index=False)
    effects_table.to_latex(out / "tabela_efeitos.tex", index=False, escape=True, float_format="%.4f")
    if effects:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        subset = effects_table[effects_table["metrica"] == "Judge"]
        ax = subset.pivot(index="termo", columns=["Modelo", "method"], values="efeito_exploratorio").plot.bar(figsize=(10, 5))
        ax.set_ylabel("Efeito exploratório em Judge; aliases I=ABCD")
        plt.tight_layout()
        plt.savefig(out / "fig_efeitos_doe.png", dpi=150)
        plt.close()
    if not table.empty:
        table.to_latex(out / "tabela_avaliacoes.tex", index=False, escape=True, float_format="%.4f")
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(9, 4))
        for (model, fidelity), group in table[table["estado"] == "completo"].groupby(["Modelo", "fase"], sort=True):
            if fidelity in {"screen", "full"}:
                ax.plot(range(1, len(group) + 1), group["Judge"].cummax(), label=f"{model} / {fidelity}")
        ax.set(xlabel="Avaliações concluídas na respetiva fase", ylabel="Melhor Judge observado")
        if ax.lines:
            ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(out / "fig_evolucao.png", dpi=150)
        plt.close(fig)
    for fidelity in ("full", "test"):
        eligible = [r for r in results if r["fidelity"] == fidelity and r["eligible"]]
        complete_models = {r["model"] for r in eligible if r["candidate"] == "B0"}
        chosen = [frames[(r["model"], r["candidate"], fidelity)] for r in eligible if r["model"] in complete_models]
        if not chosen:
            continue
        combined = pd.concat(chosen, ignore_index=True)
        phase_out = out / fidelity
        hashes = {r["csv"]: r["csv_sha256"] for r in eligible if r["model"] in complete_models}
        rag_reporting.summarize(combined, phase_out, hashes)
        grouped_comparisons(combined, phase_out)
        costs = [c for c in combined if c.endswith("seconds") or c in {"context_chars", "eval_count", "prompt_eval_count", "used_chunks", "inference_cached"}]
        combined.groupby(["Modelo", "Run"])[costs].agg(["sum", "mean", "count"]).to_csv(phase_out / "tabela_custos_completa.csv")
        combined[(combined["Judge"] == 0) | (combined["ROUGE_L"] < 0.2)].to_csv(phase_out / "tabela_erros.csv", index=False)
    if final:
        selection = read_json(directory / "selection.json")
        if selection["campaign_sha256"] != fingerprint(campaign):
            raise ValueError("Seleção incompatível.")
        expected = {(m, c) for m, w in selection["winners"].items() for c in ("B0", w["candidate"])}
        actual = {(r["model"], r["candidate"]) for r in results if r["fidelity"] == "test" and r["eligible"]}
        if expected != actual:
            raise ValueError("Não publicar resultados finais antes de concluir o teste selecionado.")
        retrieval_export(directory, store, campaign, selection)
        compact = pd.DataFrame([{"Modelo": "AMALIA" if "amalia" in r["model"] else r["model"],
                                 "Condição": "B0" if r["candidate"] == "B0" else "RAG", "n": r["n"],
                                 "Judge": r["metrics"]["Judge"], "BERTScore": r["metrics"]["BERTScore_F1"]}
                                for r in results if r["fidelity"] == "test"])
        text = ("\\def\\ragActualCampaign{" + settings["campaign"] + "}\n"
                "\\ifx\\ragActualCampaign\\ragExpectedCampaign\n" +
                compact.to_latex(index=False, escape=True, float_format="%.4f") +
                "\n\\else Resultados incompatíveis com a campanha selecionada.\\fi\n")
        temporary = out / "final.tex.tmp"
        temporary.write_text(text, encoding="utf-8")
        temporary.replace(out / "final.tex")
    save_json(out / "manifest.json", {"campaign_sha256": fingerprint(campaign), "final": final,
              "evaluations": len(results), "selection": read_json(directory / "selection.json") if final else None,
              "note": "Melhor configuração encontrada; anotação humana e conclusões não são automáticas."})
