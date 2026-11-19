"""Preparação congelada e avaliação retomável de candidatos da campanha."""
from __future__ import annotations

import copy
import importlib.metadata
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import cache, cli, config, corpus, data, generation, judge, llm, prompts, rag_index, scoring
from .corpus import fingerprint, read_json, save_json
from .optimization import candidate_id, doe_design, samples

MODULES = ("optimization.py", "optimization_store.py", "optimization_evaluation.py", "optimization_runtime.py",
           "optimization_reporting.py", "corpus.py", "rag_index.py", "retrieval.py", "generation.py", "judge.py",
           "scoring.py", "metrics.py", "llm.py", "cache.py", "cli.py", "config.py", "data.py", "prompts.py",
           "rag_reporting.py", "stats.py")


def identity(args, settings):
    catalog = (args.config.resolve().parent / settings["sources"]).resolve()
    return {"settings": settings, "catalog_path": str(catalog), "catalog_sha256": cache.digest_file(catalog),
            "train_path": str(args.train.resolve()), "train_sha256": cache.digest_file(args.train),
            "test_path": str(args.test.resolve()), "test_sha256": cache.digest_file(args.test),
            "rag_dir": str(args.rag_dir.resolve()), "ollama_url": config.OLLAMA_URL,
            "versions": {**cli._versions(), "huggingface-hub": importlib.metadata.version("huggingface-hub")},
            "code": {name: cache.digest_file(Path(__file__).parent / name) for name in MODULES},
            "generation_prompts": [prompts.SYSTEM_PROMPT, prompts.RAG_SYSTEM_PROMPT],
            "judge_prompt": prompts.JUDGE_PROMPT, "judge_schema": judge.VERDICT_SCHEMA,
            "bert_device": "cpu", "bert_layers": 12,
            "aliases": ["I=ABCD", "AB=CD", "AC=BD", "AD=BC"], "doe": doe_design(settings)}


def resolve_bert(model):
    from huggingface_hub import snapshot_download
    patterns = ["*.json", "*.txt", "*.model", "*.safetensors", "pytorch_model*.bin"]
    try:
        path = Path(snapshot_download(model, local_files_only=True, allow_patterns=patterns))
        if not any(path.glob("*.safetensors")) and not any(path.glob("pytorch_model*.bin")):
            raise FileNotFoundError("Pesos ainda não presentes no snapshot local.")
    except (OSError, ValueError):
        path = Path(snapshot_download(model, allow_patterns=patterns))
    files = {str(p.relative_to(path)): cache.digest_file(p) for p in sorted(path.rglob("*")) if p.is_file()}
    return {"model": model, "revision": path.name, "path": str(path), "files": files}


def prepare(args, settings, directory, control):
    expected = identity(args, settings)
    path = directory / "campaign.json"
    if path.exists():
        manifest = read_json(path)
        if manifest["identity"] != expected:
            raise ValueError("Campanha incompatível: código, dados ou configuração mudaram; criar outro --campaign.")
        if corpus.load_corpus(manifest["corpus_path"])["sha256"] != manifest["corpus_sha256"]:
            raise ValueError("Corpus congelado alterado.")
        for name, digest in manifest["bert"]["files"].items():
            if cache.digest_file(Path(manifest["bert"]["path"]) / name) != digest:
                raise ValueError("Snapshot de Albertina alterado.")
    else:
        train = data.load_data(args.train, args.test, "train")
        control.update(phase="corpus", total=len(corpus.load_catalog(expected["catalog_path"])["sources"]))
        corpus_path = corpus.ingest(expected["catalog_path"], args.rag_dir / "corpora", sorted(train["Tema"].unique()),
                                    control=control.check)
        collection = corpus.load_corpus(corpus_path, require_complete=False)
        control.update(corpus_path=str(corpus_path.resolve()), coverage=collection["coverage"],
                       source_failures=collection["failures"])
        if not collection["complete"]:
            raise ValueError(f"Corpus incompleto; consultar fontes/cobertura em {corpus_path}")
        control.update(phase="modelos_e_proveniência")
        control.check()
        digests = llm.model_digests(settings["models"] + [settings["judge_model"], settings["embedding_model"]])
        bert = resolve_bert(settings["bert_model"])
        manifest = {"version": 1, "identity": expected, "corpus_path": str(corpus_path.resolve()),
                    "corpus_sha256": collection["sha256"], "model_digests": digests, "bert": bert,
                    "samples": samples(train, settings)}
        save_json(path, manifest)
        save_json(directory / "doe.json", expected["doe"])
        pd.DataFrame(collection["coverage"]).to_csv(directory / "tabela_cobertura.csv", index=False)
    if llm.model_digests(list(manifest["model_digests"])) != manifest["model_digests"]:
        raise ValueError("Os modelos mudaram desde o congelamento da campanha.")
    from .optimization_reporting import source_exports
    source_exports(directory, corpus.load_corpus(manifest["corpus_path"]))
    return manifest


class Evaluator:
    def __init__(self, args, settings, directory, store, manifest, control):
        self.args, self.settings, self.directory = args, settings, Path(directory)
        self.store, self.manifest, self.control = store, manifest, control
        self.train = data.load_data(args.train, args.test, "train").sort_values("id")
        self.protected_models = llm.resident_models()
        self.active = None
        self.scorer = None

    def release(self):
        if self.active and self.active not in self.protected_models:
            llm.unload(self.active)
        self.active = None

    def use(self, model):
        self.control.check()
        if self.active != model:
            self.release()
            if llm.model_digests([model])[model] != self.manifest["model_digests"][model]:
                raise ValueError("Digest do modelo alterado durante a campanha.")
            self.active = model

    def embed(self, texts, model):
        self.use(model)
        return llm.embed(texts, model, control=self.control.check)

    def chat(self, model, messages, max_tokens=config.GEN_MAX_TOKENS, *, num_ctx=None,
             return_metadata=False, format=None, cache_attempt=0):
        options = {"max_tokens": max_tokens, "num_ctx": num_ctx or self.settings["num_ctx"],
                   "format": format, "temperature": self.settings["temperature"], "seed": self.settings["seed"]}
        key = fingerprint({"model": model, "digest": self.manifest["model_digests"][model],
                           "messages": messages, "options": options, "attempt": cache_attempt})
        response = self.store.get("inference", key)
        cached = response is not None
        if response is None:
            self.use(model)
            response = llm.chat(model, messages, max_tokens, num_ctx=options["num_ctx"], return_metadata=True,
                                format=format, keep_alive="10m", control=self.control.check)
            self.store.put("inference", key, response)
        response = copy.deepcopy(response)
        response["inference_cached"] = cached
        if cached:
            for field in ("generation_seconds", "eval_count", "prompt_eval_count"):
                response["original_" + field] = response.get(field)
                response[field] = 0
        return response if return_metadata else response["text"]

    def index(self, params):
        key = f"{params['chunk_words']}-{params['overlap_words']}"
        existing = self.store.get("indexes", key)
        if existing:
            if fingerprint(rag_index.load_index_manifest(existing["path"])) != existing["sha256"]:
                raise ValueError("Índice da campanha alterado.")
            return Path(existing["path"])
        self.control.update(phase="indexação")
        path = rag_index.build_index(self.manifest["corpus_path"], self.args.rag_dir / "indexes",
                                     params["chunk_words"], params["overlap_words"], "all", self.settings["embedding_model"],
                                     store=self.store, control=self.control.check, embed_fn=self.embed)
        value = rag_index.load_index_manifest(path)
        if value["embedding_digest"] != self.manifest["model_digests"][self.settings["embedding_model"]]:
            raise ValueError("Índice construído com outro modelo de embeddings.")
        self.store.put("indexes", key, {"path": str(path.resolve()), "sha256": fingerprint(value)})
        self.release()
        return path

    def frame(self, fidelity):
        if fidelity == "test":
            selection = self.directory / "selection.json"
            if not selection.exists() or read_json(selection)["campaign_sha256"] != fingerprint(self.manifest):
                raise ValueError("O teste exige seleção congelada compatível.")
            frame = data.load_data(self.args.train, self.args.test, "test").sort_values("id")
            repeated = set(frame["Pergunta"].str.casefold()) & set(self.train["Pergunta"].str.casefold())
            save_json(self.directory / "test_caveats.json", {"duplicated_questions": sorted(repeated),
                      "note": "O teste já foi avaliado na Meta 2, mas não é usado para ajustar a pesquisa."})
            return frame
        if fidelity not in self.manifest["samples"]:
            raise ValueError("Fase de avaliação desconhecida.")
        return self.train[self.train["id"].isin(self.manifest["samples"][fidelity])]

    def validate_result(self, result):
        path = self.directory / result["csv"]
        if cache.digest_file(path) != result["csv_sha256"]:
            raise ValueError("Tabela de avaliação alterada após o checkpoint.")
        phase = read_json(path.parent / "manifest.json")
        if phase["campaign_sha256"] != fingerprint(self.manifest) or phase["question_ids"] != result["question_ids"]:
            raise ValueError("Proveniência de avaliação incompatível.")

    def evaluate(self, model, params, fidelity):
        self.control.check()
        frame = self.frame(fidelity)
        identifier = candidate_id(params)
        if fidelity == "test":
            winner = read_json(self.directory / "selection.json")["winners"][model]["candidate"]
            if identifier not in {"B0", winner}:
                raise ValueError("O teste só pode avaliar B0 e o vencedor congelado.")
        key = fingerprint([model, params, fidelity])
        previous = self.store.get("evaluations", key)
        if previous:
            self.validate_result(previous)
            return previous
        started = time.perf_counter()
        directory = self.directory / "candidates" / cache._model_name(model) / identifier / ("test" if fidelity == "test" else "train")
        output = directory / fidelity
        ids = frame["id"].tolist()
        self.control.update(model=model, candidate=identifier, fidelity=fidelity, completed=0, total=len(frame))
        index_path = self.index(params) if params["method"] != "none" else None
        phase_manifest = {"campaign_sha256": fingerprint(self.manifest), "model": model, "params": params,
                          "fidelity": fidelity, "question_ids": ids,
                          "index": rag_index.load_index_manifest(index_path) if index_path else None}
        cache.ensure_manifest(output, phase_manifest)
        pred_path = cache.preds_path(model, directory)
        verdict_path = cache.judge_path(model, self.settings["judge_model"], directory)

        def progress(path):
            def tick():
                count = self.store.count(str(path.resolve()), ids)
                self.control.update(completed=count)
                self.control.check()
            return tick

        # A pré-recuperação evita alternar bge-m3 e o gerador a cada pergunta.
        if index_path:
            self.control.update(phase="recuperação")
            retriever = rag_index.ExternalRetriever(index_path, params["top_k"], params["method"], embed_fn=self.embed)
            for number, row in enumerate(frame.itertuples(), 1):
                self.control.check()
                retrieval_key = fingerprint([model, params, row.id])
                if self.store.get("prefetch", retrieval_key) is None:
                    _, seconds, cached = retriever.retrieve(row.Pergunta)
                    self.store.put("prefetch", retrieval_key, {"seconds": seconds, "cached": cached})
                self.control.update(completed=number)
            self.release()
        self.control.update(phase="geração", completed=0)
        generation.generate(frame, [model], params["method"] != "none", params["top_k"], directory,
                            index_path=index_path, method=params["method"] if index_path else "dense",
                            context_chars=params["context_chars"], num_ctx=self.settings["num_ctx"], telemetry=True,
                            store=self.store, control=progress(pred_path), chat_fn=self.chat)
        self.release()
        self.control.update(phase="julgamento", completed=0)
        judge.judge(frame, [model], self.settings["judge_model"], directory, store=self.store,
                    control=progress(verdict_path), chat_fn=self.chat, structured=True,
                    attempts=self.settings["judge_attempts"])
        self.release()
        self.control.update(phase="BERTScore_CPU", completed=0)
        result = scoring.build_results(frame, [model], self.settings["judge_model"], directory, store=self.store)
        if self.scorer is None:
            from bert_score import BERTScorer
            self.scorer = BERTScorer(model_type=self.manifest["bert"]["path"], num_layers=12, device="cpu", batch_size=1)
        bert_done = 0
        def bert_progress():
            nonlocal bert_done
            self.control.update(completed=bert_done)
            self.control.check()
            bert_done += 1
        result = scoring.add_bertscore(result, self.manifest["bert"]["path"], num_layers=12, device="cpu",
                                      store=self.store, control=bert_progress, scorer=self.scorer)
        predictions = cache.read_cache(pred_path, self.store)
        for i, row in result.iterrows():
            prediction = predictions[row["id"]]
            for field in ("generation_seconds", "retrieval_seconds", "context_chars", "eval_count", "prompt_eval_count"):
                result.loc[i, field] = prediction.get(field, float("nan"))
            result.loc[i, "used_chunks"] = len(prediction.get("used_context", []))
            result.loc[i, "retrieval_cached"] = prediction.get("retrieval_cached", False)
            result.loc[i, "inference_cached"] = prediction.get("inference_cached", False)
            prefetch = self.store.get("prefetch", fingerprint([model, params, row["id"]]), {})
            result.loc[i, "retrieval_prefetch_seconds"] = prefetch.get("seconds", 0)
        result["Run"], result["Fidelity"] = identifier, fidelity
        for field, value in params.items():
            result["param_" + field] = value
        valid = np.isfinite(result[config.METRICS].to_numpy(dtype=float))
        eligible = bool(valid.all())
        result["Estado_experiencia"] = "completa" if eligible else "inválida"
        output.mkdir(parents=True, exist_ok=True)
        csv = output / "all_results.csv"
        temporary = csv.with_suffix(".tmp")
        result.to_csv(temporary, index=False, encoding="utf-8")
        temporary.replace(csv)
        cache.export_cache(pred_path, self.store)
        cache.export_cache(verdict_path, self.store)
        summary = {"model": model, "candidate": identifier, "params": params, "fidelity": fidelity,
                   "split": "test" if fidelity == "test" else "train", "eligible": eligible,
                   "question_ids": ids, "n": len(frame), "completed_at": time.time(),
                   "elapsed_seconds": time.perf_counter() - started,
                   "metrics": {metric: float(result[metric].mean()) if valid[:, i].all() else None
                               for i, metric in enumerate(config.METRICS)},
                   "valid_counts": {metric: int(valid[:, i].sum()) for i, metric in enumerate(config.METRICS)},
                   "csv": str(csv.relative_to(self.directory)), "csv_sha256": cache.digest_file(csv),
                   "predictions": str(pred_path.relative_to(self.directory)),
                   "reason": "" if eligible else "Métricas em falta/não finitas; candidato inelegível"}
        self.store.put("evaluations", key, summary)
        self.control.update(completed=len(frame), last_evaluation=summary)
        if fidelity == "full":
            from .optimization import rank_results
            ranking = rank_results([r for r in self.store.records("evaluations").values()
                                    if r["model"] == model and r["fidelity"] == "full"])
            if ranking:
                self.control.update(best_confirmed=ranking[0])
        if fidelity == "pilot":
            self.control.update(estimated_full_candidate_seconds=summary["elapsed_seconds"] / len(frame) * len(self.train))
        return summary
