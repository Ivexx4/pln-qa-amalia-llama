"""DOE fracionado e seleção sem acesso aos resultados de teste."""
from __future__ import annotations

import itertools
import math
import random
import re
from pathlib import Path

from . import config
from .corpus import fingerprint, read_json, save_json

DEFAULT_CONFIG = config.ROOT_DIR / "configs" / "rag_optimization.json"
FACTORS = ("method", "top_k", "chunk_words", "overlap_words", "context_chars")
NUMERIC_FACTORS = FACTORS[1:]


def candidate_id(params):
    return "B0" if params["method"] == "none" else "C-" + fingerprint(params)[:20]


def baseline(settings):
    return {**settings["reference"], "method": "none"}


def candidates(settings):
    return [dict(zip(FACTORS, values, strict=True))
            for values in itertools.product(*(settings["space"][key] for key in FACTORS))]


def load_settings(path=DEFAULT_CONFIG, campaign=None):
    value = read_json(path)
    required = {"version", "campaign", "sources", "models", "judge_model", "embedding_model", "bert_model",
                "seed", "temperature", "max_output_tokens", "num_ctx", "space", "reference", "screen_per_theme",
                "initial_promotions", "max_hours", "min_free_gib", "require_ac", "judge_attempts", "failure_limit"}
    if set(value) != required or value["version"] != 1:
        raise ValueError("Configuração da otimização incompleta ou com campos desconhecidos.")
    if campaign:
        value["campaign"] = campaign
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", value["campaign"]):
        raise ValueError("Nome de campanha inválido.")
    if (value["seed"], value["temperature"], value["max_output_tokens"], value["num_ctx"]) != (42, 0, 120, 8192):
        raise ValueError("O protocolo fixa seed=42, temperatura=0, saída=120 e janela=8192.")
    if set(value["space"]) != set(FACTORS) or set(value["reference"]) != set(FACTORS):
        raise ValueError("Fatores desconhecidos.")
    for key, levels in value["space"].items():
        if not levels or len(levels) != len(set(levels)) or value["reference"][key] not in levels:
            raise ValueError(f"Níveis inválidos para {key}.")
        if key != "method" and (any(type(v) is not int for v in levels) or levels != sorted(levels)):
            raise ValueError("Os níveis quantitativos devem ser inteiros crescentes.")
    for item in candidates(value):
        if (item["method"] not in {"dense", "tfidf", "hybrid"} or item["top_k"] < 1
                or item["context_chars"] < 1 or not 0 <= item["overlap_words"] < item["chunk_words"]):
            raise ValueError("Combinação de pesquisa inválida.")
    for key in ("screen_per_theme", "initial_promotions", "judge_attempts", "failure_limit"):
        if type(value[key]) is not int or value[key] < 1:
            raise ValueError(f"{key} deve ser inteiro positivo.")
    if not isinstance(value["min_free_gib"], (float, int)) or not math.isfinite(value["min_free_gib"]) or value["min_free_gib"] < 0:
        raise ValueError("min_free_gib inválido.")
    if value["max_hours"] is not None and (not math.isfinite(value["max_hours"]) or value["max_hours"] <= 0):
        raise ValueError("Limite de horas inválido.")
    if type(value["require_ac"]) is not bool or value["judge_attempts"] > 3:
        raise ValueError("require_ac deve ser booleano; máximo de três tentativas de veredito.")
    if (not isinstance(value["models"], list) or not value["models"]
            or not all(isinstance(m, str) and m.strip() for m in value["models"])
            or len(set(value["models"])) != len(value["models"])
            or value["judge_model"] in value["models"]):
        raise ValueError("Modelos e juiz inválidos.")
    return value


def doe_design(settings):
    """I=ABCD: efeitos principais separados; AB=CD, AC=BD e AD=BC."""
    rows = []
    for method in settings["space"]["method"]:
        for a, b, c in itertools.product((-1, 1), repeat=3):
            signs = (a, b, c, a * b * c)
            params = {"method": method}
            params.update({key: settings["space"][key][0 if sign == -1 else -1]
                           for key, sign in zip(NUMERIC_FACTORS, signs, strict=True)})
            rows.append({"params": params, "origin": "DOE", "signs": dict(zip("ABCD", signs, strict=True))})
        rows.append({"params": {**settings["reference"], "method": method}, "origin": "centro", "signs": {}})
    for key, level in (("top_k", 1), ("top_k", 5), ("chunk_words", 128),
                       ("chunk_words", 512), ("overlap_words", 0)):
        if level in settings["space"][key]:
            rows.append({"params": {**settings["reference"], key: level}, "origin": "OFAT", "signs": {}})
    unique = {candidate_id(row["params"]): row for row in rows}
    result = [{"id": key, **row} for key, row in sorted(unique.items())]
    random.Random(settings["seed"]).shuffle(result)
    return result


def samples(train, settings):
    """A amostra do piloto é sempre subconjunto da amostra de triagem."""
    screening, pilot = [], []
    for _, group in train.groupby("Tema", sort=True):
        ids = group.sort_values("id")["id"].tolist()
        random.Random(settings["seed"]).shuffle(ids)
        pilot.extend(ids[:1])
        screening.extend(ids[:settings["screen_per_theme"]])
    return {"pilot": sorted(pilot), "screen": sorted(screening), "full": sorted(train["id"])}


def rank_results(results):
    return sorted((r for r in results if r["eligible"] and r["candidate"] != "B0"),
                  key=lambda r: (-r["metrics"]["Judge"], -r["metrics"]["BERTScore_F1"], r["candidate"]))


class Search:
    """Avalia o plano DOE no treino e só depois congela o teste."""
    def __init__(self, settings, store, evaluator, directory, control):
        self.settings, self.store, self.evaluator = settings, store, evaluator
        self.directory, self.control = Path(directory), control
        self.design = doe_design(settings)

    def close(self):
        return None

    def state(self, model):
        return self.store.get("scheduler", model, {"phase": "doe", "failures": 0})

    def save(self, model, state):
        self.store.put("scheduler", model, state, mutable=True)
        self.control.update(schedulers=self.store.records("scheduler"))

    def results(self, model, fidelity):
        return [r for r in self.store.records("evaluations").values()
                if r["model"] == model and r["fidelity"] == fidelity and r["split"] == "train"]

    def screen(self, model, params):
        result = self.evaluator.evaluate(model, params, "screen")
        state = self.state(model)
        assessed = state.setdefault("assessed", [])
        if result["candidate"] not in assessed:
            state["failures"] = 0 if result["eligible"] else state["failures"] + 1
            assessed.append(result["candidate"])
            self.save(model, state)
        if state["failures"] >= self.settings["failure_limit"]:
            raise ValueError("Três candidatos consecutivos sem métricas válidas; inspecionar os diagnósticos.")
        return result

    def promote(self, model, ids, count):
        pool = [r for r in self.results(model, "screen") if r["candidate"] in ids]
        for result in rank_results(pool)[:count]:
            self.evaluator.evaluate(model, result["params"], "full")

    def best(self, model):
        ranking = rank_results(self.results(model, "full"))
        if not ranking:
            raise ValueError(f"Sem candidato confirmado elegível: {model}")
        return ranking[0]

    def run(self, finalize=False):
        if (self.directory / "selection.json").exists():
            return self.finalize()
        if finalize:
            return self.finalize()
        settings = self.settings
        for model in settings["models"]:
            for params in (baseline(settings), settings["reference"]):
                result = self.evaluator.evaluate(model, params, "pilot")
                if not result["eligible"]:
                    raise ValueError("Piloto sem métricas válidas; não iniciar pesquisa.")
        self.store.put("milestones", "pilot_passed", True)
        self.control.update(pilot_passed=True)
        for model in settings["models"]:
            for params in (baseline(settings), settings["reference"]):
                result = self.evaluator.evaluate(model, params, "full")
                if not result["eligible"]:
                    raise ValueError("B0/R0 de treino sem métricas válidas.")
        for model in settings["models"]:
            state = self.state(model)
            if state["phase"] == "doe":
                for row in self.design:
                    self.control.check()
                    self.screen(model, row["params"])
                ids = [r["candidate"] for r in self.results(model, "screen")]
                self.promote(model, ids, settings["initial_promotions"])
                state = self.state(model)
                state.update(phase="stopped", reason="DOE concluído")
                self.save(model, state)
            save_json(self.directory / "best_so_far.json", {m: self.best(m) for m in settings["models"]})
            from .optimization_reporting import summarize
            summarize(self.directory, self.store, final=False)
        return self.finalize()

    def finalize(self):
        path = self.directory / "selection.json"
        value = {"campaign_sha256": fingerprint(self.evaluator.manifest),
                 "winners": {m: self.best(m) for m in self.settings["models"]},
                 "rule": "treino completo: Judge, BERTScore, ID; teste fora da pesquisa"}
        if path.exists() and read_json(path) != value:
            raise ValueError("Seleção congelada incompatível; não voltar a otimizar após o teste.")
        for winner in value["winners"].values():
            self.evaluator.validate_result(winner)
        save_json(path, value)
        self.control.update(finalizing=True)
        for model, winner in value["winners"].items():
            for params in (baseline(self.settings), winner["params"]):
                result = self.evaluator.evaluate(model, params, "test")
                if not result["eligible"]:
                    raise ValueError("Teste incompleto ou com métricas inválidas; não publicar como final.")
        from .optimization_reporting import summarize
        summarize(self.directory, self.store, final=True)
        self.store.put("milestones", "complete", True)
        self.control.update(status="complete", reason="teste final concluído", finalizing=True)
