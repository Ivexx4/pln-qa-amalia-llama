"""Protocolo autónomo offline: DOE, fidelidades, checkpoints e processos reais."""
import copy
import io
import json
import subprocess
import sys
import tempfile
import time
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd

from qa_pipeline import cache, config, corpus, data, generation, judge, llm, rag_index, scoring
from qa_pipeline import optimization as opt
from qa_pipeline import optimization_evaluation as evaluation
from qa_pipeline import optimization_reporting as reporting
from qa_pipeline import optimization_runtime as runtime
from qa_pipeline.optimization_store import Store
from test_rag import TemporaryTests, fake_digests, fake_embed, save_corpus


class Control:
    def __init__(self):
        self.state = {}
        self.check = Mock()

    def update(self, **fields):
        self.state.update(fields)


class FakeEvaluator:
    def __init__(self, store, directory):
        self.store, self.directory = store, directory
        self.manifest = {"fixture": True}
        self.calls = []
        self.after = None
        self.invalid = set()

    def evaluate(self, model, params, fidelity):
        key = corpus.fingerprint([model, params, fidelity])
        previous = self.store.get("evaluations", key)
        if previous:
            return previous
        identifier = opt.candidate_id(params)
        if fidelity == "test":
            assert (self.directory / "selection.json").exists()
        self.calls.append((model, identifier, fidelity))
        result = {"model": model, "candidate": identifier, "params": params, "fidelity": fidelity,
                  "split": "test" if fidelity == "test" else "train", "eligible": identifier not in self.invalid,
                  "metrics": {"Judge": 0.5, "BERTScore_F1": 0.8}, "question_ids": ["q1"]}
        self.store.put("evaluations", key, result)
        if self.after:
            self.after(result)
        return result

    def validate_result(self, result):
        pass


class DesignTests(TemporaryTests):
    def test_finite_space_and_doe_resolution_four(self):
        settings = opt.load_settings()
        self.assertEqual(len(opt.candidates(settings)), 324)
        design = opt.doe_design(settings)
        self.assertEqual(len(design), 32)
        self.assertEqual(len({p["id"] for p in design}), 32)
        self.assertEqual(design, opt.doe_design(settings))
        for method in settings["space"]["method"]:
            points = [r["signs"] for r in design if r["origin"] == "DOE" and r["params"]["method"] == method]
            matrix = np.array([[p[s] for s in "ABCD"] for p in points])
            np.testing.assert_array_equal(matrix.T @ matrix, np.eye(4) * 8)
            self.assertTrue(all(p["D"] == p["A"] * p["B"] * p["C"] for p in points))

    def test_invalid_settings_rejected_before_work(self):
        for field, value in (("campaign", "../escape"), ("initial_promotions", 0), ("temperature", 1),
                             ("num_ctx", 2048), ("min_judge_gain", float("nan"))):
            settings = opt.load_settings()
            settings[field] = value
            path = self.root / "config.json"
            corpus.save_json(path, settings)
            with self.assertRaises(ValueError):
                opt.load_settings(path)
        settings = opt.load_settings()
        settings["space"]["overlap_words"] = [0, 32, 256]
        corpus.save_json(path, settings)
        with self.assertRaises(ValueError):
            opt.load_settings(path)

    def test_stratification_stable_and_pilot_subset(self):
        frame = data.load_data(config.TRAIN_PATH, config.TEST_PATH, "train")
        result = opt.samples(frame, opt.load_settings())
        self.assertEqual([len(result[k]) for k in ("pilot", "screen", "full")], [23, 46, 362])
        self.assertLessEqual(set(result["pilot"]), set(result["screen"]))
        self.assertEqual(result, opt.samples(frame.iloc[::-1], opt.load_settings()))

    def test_eligible_ranking_excludes_baseline_and_failures(self):
        old = {"metrics": {"Judge": 0.5, "BERTScore_F1": 0.8}}
        a = {**old, "candidate": "a", "eligible": True}
        self.assertEqual(opt.rank_results([{**a, "candidate": "B0"}, {**a, "eligible": False}, a]), [a])

    def test_plan_and_status_without_network_or_writes(self):
        with patch.object(llm, "chat", side_effect=AssertionError), patch.object(corpus, "ingest", side_effect=AssertionError):
            for command in ("plan", "status"):
                with redirect_stdout(io.StringIO()):
                    runtime.main([command, "--output-dir", str(self.root / "absent")])
        self.assertFalse((self.root / "absent").exists())


class StoreTests(TemporaryTests):
    def test_transaction_immutable_and_reopen_count(self):
        path = self.root / "cache.sqlite3"
        with Store(path) as store:
            store.put("n", "1", {"value": 2})
            with self.assertRaises(ValueError):
                store.put("n", "1", {"value": 3})
            with self.assertRaises(ValueError):
                store.put("n", "nan", float("nan"))
            self.assertEqual(store.count("n", ["1", "2"]), 1)
        with Store(path) as store:
            self.assertEqual(store.get("n", "1"), {"value": 2})
            store.connection.execute("UPDATE records SET payload='{}'")
            store.connection.commit()
            with self.assertRaisesRegex(ValueError, "adulterado"):
                store.get("n", "1")

    def test_generation_pause_after_saved_answer(self):
        frame = pd.DataFrame([{"id": str(i), "Pergunta": "Pergunta " + str(i)} for i in range(3)])
        with Store(self.root / "db") as store:
            calls = Mock(return_value="Resposta")
            count = 0
            def tick():
                nonlocal count
                count += 1
                if count == 2:
                    raise runtime.Interruption("paused", "teste")
            with self.assertRaises(runtime.Interruption):
                generation.generate(frame, ["m"], run_dir=self.root, store=store, control=tick, chat_fn=calls)
            self.assertEqual(store.count(str(cache.preds_path("m", self.root).resolve()), frame["id"]), 1)
            generation.generate(frame, ["m"], run_dir=self.root, store=store, chat_fn=calls)
            self.assertEqual(calls.call_count, 3)

    def test_judge_invalid_retries_and_attempt_checkpoints(self):
        frame = pd.DataFrame([{"id": "q", "Pergunta": "Q?", "Resposta": "R"}])
        with Store(self.root / "db") as store:
            cache.append_cache(cache.preds_path("m", self.root), {"id": "q", "question_sha256": cache.digest_text("Q?"), "pred": "R"}, store)
            outputs = Mock(side_effect=["inválido", "{}", '{"veredito":"CORRETO"}'])
            judge.judge(frame, ["m"], "j", self.root, store=store, chat_fn=outputs, structured=True)
            result = cache.read_cache(cache.judge_path("m", "j", self.root), store)["q"]
            self.assertEqual(len(result["attempts"]), 3)
            self.assertEqual(result["judge"], 1)
            judge.judge(frame, ["m"], "j", self.root, store=store, chat_fn=outputs, structured=True)
            self.assertEqual(outputs.call_count, 3)

    def test_bertscore_checkpoint_survives_pause(self):
        import torch
        frame = pd.DataFrame({"Pred": ["A", "B"], "Gold": ["C", "D"]})
        scorer = Mock()
        scorer.score.return_value = (None, None, torch.tensor([0.8]))
        tick = Mock(side_effect=[None, runtime.Interruption("paused", "teste")])
        with Store(self.root / "db") as store:
            with self.assertRaises(runtime.Interruption):
                scoring.add_bertscore(frame.copy(), "fake", store=store, control=tick, scorer=scorer, device="cpu")
            scoring.add_bertscore(frame.copy(), "fake", store=store, scorer=scorer, device="cpu")
            self.assertEqual(scorer.score.call_count, 2)
            scorer.score.return_value = (None, None, torch.tensor([float("nan")]))
            with self.assertRaises(ValueError):
                scoring.add_bertscore(pd.DataFrame({"Pred": ["E"], "Gold": ["F"]}), "fake", store=store, scorer=scorer)

    def test_index_batch_resume_uses_saved_vectors(self):
        source = save_corpus(self.root / "corpus.json")
        embeddings = Mock(side_effect=fake_embed)
        count = 0
        def tick():
            nonlocal count
            count += 1
            if count == 2:
                raise runtime.Interruption("stopped", "teste")
        with Store(self.root / "db") as store, patch.object(llm, "model_digests", side_effect=fake_digests):
            with self.assertRaises(runtime.Interruption):
                rag_index.build_index(source, self.root / "indexes", size=2, overlap=0, store=store, control=tick, embed_fn=embeddings)
            first = embeddings.call_args_list[0].args[0]
            path = rag_index.build_index(source, self.root / "indexes", size=2, overlap=0, store=store, embed_fn=embeddings)
            self.assertEqual(sum(len(c.args[0]) for c in embeddings.call_args_list), rag_index.load_index_manifest(path)["count"])
            self.assertEqual(len(first), 32)

    def test_corpus_pause_not_swallowed_as_document_failure(self):
        catalog = self.root / "sources.json"
        corpus.save_json(catalog, {"version": 1, "sources": [{"id": "s", "url": "https://example.org/a", "title": "T", "language": "pt", "themes": ["T"]}]})
        with self.assertRaises(runtime.Interruption):
            corpus.ingest(catalog, self.root / "corpora", ["T"], control=Mock(side_effect=runtime.Interruption("paused", "teste")))
        self.assertFalse((self.root / "corpora").exists())


class SearchTests(TemporaryTests):
    def setUp(self):
        super().setUp()
        self.settings = opt.load_settings()
        self.settings.update(models=["m"])
        self.store = Store(self.root / "db")
        self.evaluator = FakeEvaluator(self.store, self.root)
        self.search = opt.Search(self.settings, self.store, self.evaluator, self.root, Control())
        self.search.design = self.search.design[:2]
        self.report = patch.object(reporting, "summarize")
        self.report.start()

    def tearDown(self):
        self.report.stop()
        self.store.close()
        super().tearDown()

    def test_doe_selection_and_finalization_idempotence(self):
        self.search.run()
        self.assertEqual(self.search.state("m")["reason"], "DOE concluído")
        self.assertEqual(len(self.search.results("m", "screen")), 2)
        self.assertTrue(self.store.get("milestones", "complete"))
        count = len(self.evaluator.calls)
        self.search.run()
        self.assertEqual(len(self.evaluator.calls), count)
        self.assertEqual(len([c for c in self.evaluator.calls if c[2] == "test"]), 2)
        best = self.search.best("m")
        self.assertEqual(corpus.read_json(self.root / "selection.json")["winners"]["m"], best)
        self.assertEqual(best["fidelity"], "full")

    def test_resume_after_screen_checkpoint(self):
        def interrupt(result):
            if result["fidelity"] == "screen" and len(self.search.results("m", "screen")) == 1:
                raise runtime.Interruption("stopped", "após o primeiro ponto do DOE")
        self.evaluator.after = interrupt
        with self.assertRaises(runtime.Interruption):
            self.search.run()
        self.assertFalse((self.root / "selection.json").exists())
        self.assertEqual(self.search.state("m")["phase"], "doe")
        self.evaluator.after = None
        self.search.run()
        self.assertEqual(len(self.search.results("m", "screen")), 2)
        self.assertEqual(len(self.evaluator.calls), len(set(self.evaluator.calls)))

    def test_finalization_without_confirmed_candidate_refused(self):
        with self.assertRaisesRegex(ValueError, "confirmado"):
            self.search.run(finalize=True)
        self.assertFalse((self.root / "selection.json").exists())

    def test_cached_failures_not_double_counted(self):
        params = self.search.design[0]["params"]
        self.evaluator.invalid.add(opt.candidate_id(params))
        self.search.screen("m", params)
        self.search.screen("m", params)
        self.assertEqual(self.search.state("m")["failures"], 1)

    def test_three_invalid_candidates_pause_search(self):
        self.search.design = [{"params": p} for p in opt.candidates(self.settings)[:3]]
        self.evaluator.invalid = {opt.candidate_id(row["params"]) for row in self.search.design}
        with self.assertRaisesRegex(ValueError, "consecutivos"):
            self.search.run()
        self.assertFalse((self.root / "selection.json").exists())


class EvaluatorTests(TemporaryTests):
    def setUp(self):
        super().setUp()
        header = "Autor\tTema\tMetodo\tPergunta\tResposta\n"
        self.train, self.test = self.root / "train.tsv", self.root / "test.tsv"
        self.train.write_text(header + "A\tGeografia\tHUM\tCapital de Portugal?\tLisboa\nA\tGeografia\tLLM\tCapital de França?\tParis\n", encoding="utf-8")
        self.test.write_text(header + "A\tGeografia\tHUM\tCapital francesa?\tParis\n", encoding="utf-8")
        self.args = SimpleNamespace(train=self.train, test=self.test, rag_dir=self.root / "rag", config=opt.DEFAULT_CONFIG)
        self.settings = opt.load_settings()
        self.settings["models"] = ["m"]
        frame = data.load_data(self.train, self.test, "train")
        self.manifest = {"identity": {"settings": self.settings}, "samples": opt.samples(frame, self.settings),
                         "model_digests": fake_digests(["m", self.settings["judge_model"], self.settings["embedding_model"]]),
                         "corpus_path": str(save_corpus(self.root / "corpus.json")), "bert": {"path": str(self.root / "bert")}}
        corpus.save_json(self.root / "campaign.json", self.manifest)
        self.store = Store(self.root / "db")
        self.patches = [patch.object(llm, "resident_models", return_value=set()), patch.object(llm, "model_digests", side_effect=fake_digests),
                        patch.object(llm, "unload"), patch.object(llm, "embed", side_effect=lambda texts, model, **kw: fake_embed(texts, model))]
        for p in self.patches:
            p.start()
        self.evaluator = evaluation.Evaluator(self.args, self.settings, self.root, self.store, self.manifest, Control())
        import torch
        self.evaluator.scorer = Mock()
        self.evaluator.scorer.score.return_value = (None, None, torch.tensor([0.8]))
        self.chat = patch.object(llm, "chat", side_effect=self.fake_chat).start()

    @staticmethod
    def fake_chat(model, messages, *args, **kwargs):
        return {"text": '{"veredito":"CORRETO"}' if kwargs.get("format") else "Lisboa",
                "generation_seconds": 0.1, "eval_count": 2, "prompt_eval_count": 12}

    def tearDown(self):
        patch.stopall()
        self.store.close()
        super().tearDown()

    def test_fidelities_share_per_question_but_not_tables(self):
        params = opt.baseline(self.settings)
        pilot = self.evaluator.evaluate("m", params, "pilot")
        self.assertEqual(self.chat.call_count, 2)
        full = self.evaluator.evaluate("m", params, "full")
        self.assertEqual(self.chat.call_count, 4)
        self.evaluator.evaluate("m", params, "screen")
        self.assertEqual(self.chat.call_count, 4)
        self.assertNotEqual(pilot["csv"], full["csv"])
        self.assertEqual(len(reporting.read_result(self.root, full, self.manifest)), 2)

    def test_no_test_before_selection_and_only_winner_afterwards(self):
        with self.assertRaises(ValueError):
            self.evaluator.evaluate("m", self.settings["reference"], "test")
        corpus.save_json(self.root / "selection.json", {"campaign_sha256": corpus.fingerprint(self.manifest),
                        "winners": {"m": {"candidate": opt.candidate_id(self.settings["reference"])}}})
        other = {**self.settings["reference"], "top_k": 8}
        with self.assertRaises(ValueError):
            self.evaluator.evaluate("m", other, "test")
        self.assertEqual(len(self.evaluator.frame("test")), 1)

    def test_inference_cache_options_and_digest(self):
        messages = [{"role": "user", "content": "Q"}]
        first = self.evaluator.chat("m", messages, return_metadata=True)
        second = self.evaluator.chat("m", messages, return_metadata=True)
        self.assertFalse(first["inference_cached"])
        self.assertTrue(second["inference_cached"])
        self.assertEqual(second["eval_count"], 0)
        self.assertEqual(second["original_eval_count"], 2)
        self.evaluator.chat("m", messages, max_tokens=32)
        self.assertEqual(self.chat.call_count, 2)
        self.evaluator.release()
        with patch.object(llm, "model_digests", return_value={"m": "changed"}), self.assertRaises(ValueError):
            self.evaluator.chat("m", [{"role": "user", "content": "NEW"}])

    def test_judge_pause_between_attempts_preserves_outputs(self):
        model = self.settings["judge_model"]
        messages = [{"role": "user", "content": "Q"}]
        first = self.evaluator.chat(model, messages, format=judge.VERDICT_SCHEMA, cache_attempt=0)
        self.evaluator.control.check.side_effect = runtime.Interruption("paused", "entre tentativas")
        with self.assertRaises(runtime.Interruption):
            self.evaluator.chat(model, messages, format=judge.VERDICT_SCHEMA, cache_attempt=1)
        self.evaluator.control.check.side_effect = None
        self.assertEqual(self.evaluator.chat(model, messages, format=judge.VERDICT_SCHEMA, cache_attempt=0), first)
        self.evaluator.chat(model, messages, format=judge.VERDICT_SCHEMA, cache_attempt=1)
        self.assertEqual(self.chat.call_count, 2)

    def test_manifest_change_refuses_resume_before_ingestion(self):
        args = self.args
        with patch.object(evaluation, "identity", return_value={"changed": True}), patch.object(corpus, "ingest") as ingest:
            with self.assertRaisesRegex(ValueError, "incompatível"):
                evaluation.prepare(args, self.settings, self.root, Control())
            ingest.assert_not_called()

    def test_protected_models_not_unloaded(self):
        self.evaluator.protected_models = {"m"}
        self.evaluator.active = "m"
        self.evaluator.release()
        llm.unload.assert_not_called()

    def test_invalid_verdict_ineligible_not_zero(self):
        self.chat.side_effect = lambda *a, **k: {"text": "inválido", "eval_count": None, "prompt_eval_count": None}
        result = self.evaluator.evaluate("m", opt.baseline(self.settings), "pilot")
        self.assertFalse(result["eligible"])
        self.assertIsNone(result["metrics"]["Judge"])
        self.assertEqual(result["valid_counts"]["Judge"], 0)

    def test_full_rag_reporting_annotations_and_tamper_detection(self):
        base = self.evaluator.evaluate("m", opt.baseline(self.settings), "full")
        winner = self.evaluator.evaluate("m", self.settings["reference"], "full")
        selection = {"campaign_sha256": corpus.fingerprint(self.manifest), "winners": {"m": winner}}
        corpus.save_json(self.root / "selection.json", selection)
        for params in (opt.baseline(self.settings), self.settings["reference"]):
            self.evaluator.evaluate("m", params, "test")
        reporting.summarize(self.root, self.store, final=True)
        self.assertTrue((self.root / "exports" / "final.tex").exists())
        annotations = self.root / "retrieval_evaluation" / "annotations.csv"
        frame = pd.read_csv(annotations, dtype=str, keep_default_na=False)
        frame["relevance"] = "1"
        frame.to_csv(annotations, index=False)
        before = annotations.read_bytes()
        reporting.retrieval_export(self.root, self.store, self.manifest, selection)
        self.assertEqual(before, annotations.read_bytes())
        self.assertTrue((annotations.parent / "tabela_recuperacao.csv").exists())
        (self.root / base["csv"]).write_text("alterado", encoding="utf-8")
        with self.assertRaises(ValueError):
            self.evaluator.evaluate("m", opt.baseline(self.settings), "full")


class RuntimeTests(TemporaryTests):
    def test_os_lock_exclusion_and_release(self):
        with runtime.Lock(self.root / "worker.lock"):
            self.assertTrue(runtime.running(self.root))
            with self.assertRaises(RuntimeError):
                with runtime.Lock(self.root / "worker.lock"):
                    pass
        self.assertFalse(runtime.running(self.root))

    def test_resources_manual_stop_and_budget(self):
        settings = opt.load_settings()
        with patch.object(runtime, "prevent_sleep"), patch.object(runtime, "on_ac_power", return_value=False):
            with runtime.Control(self.root, settings) as control:
                with self.assertRaises(runtime.Interruption) as raised:
                    control.check()
                self.assertEqual(raised.exception.status, "paused_resources")
                corpus.save_json(self.root / "request.json", {"command": "stop"})
                with self.assertRaises(runtime.Interruption) as raised:
                    control.check()
                self.assertEqual(raised.exception.status, "stopped")
                corpus.save_json(self.root / "request.json", {"command": None})
                settings["max_hours"] = 0.000001
                control.elapsed = 100
                with self.assertRaises(runtime.FinishRequested):
                    control.check()

    def test_persistent_transport_failures_pause_after_three(self):
        import requests
        settings = opt.load_settings()
        settings.update(require_ac=False, min_free_gib=0)
        args = SimpleNamespace(simulate=False, command="start")
        with patch.object(runtime, "prevent_sleep"), patch.object(evaluation, "prepare", return_value={}), \
             patch.object(evaluation, "Evaluator"), patch.object(runtime, "Search") as search, \
             patch.object(runtime.time, "sleep"), patch.object(runtime.traceback, "print_exc"):
            search.return_value.run.side_effect = requests.Timeout("persistente")
            runtime.worker(args, settings, self.root)
        self.assertEqual(search.return_value.run.call_count, 3)
        state = corpus.read_json(self.root / "state.json")
        self.assertEqual(state["status"], "paused_error")
        self.assertIn("persistente", state["reason"])
        self.assertFalse(runtime.running(self.root))

    def test_low_disk_pauses_before_work(self):
        settings = opt.load_settings()
        with patch.object(runtime, "prevent_sleep"), patch.object(runtime.shutil, "disk_usage", return_value=SimpleNamespace(free=0)):
            with runtime.Control(self.root, settings) as control, self.assertRaises(runtime.Interruption):
                control.check()

    def test_detached_worker_pause_resume_stop_checkpoints(self):
        settings = opt.load_settings()
        settings.update(require_ac=False, min_free_gib=0, campaign="offline")
        path = self.root / "config.json"
        corpus.save_json(path, settings)
        common = ["--config", str(path), "--output-dir", str(self.root / "results"), "--simulate"]
        script = config.ROOT_DIR / "scripts" / "rag_optimize.py"
        directory = self.root / "results" / "offline"
        def command(name, *args):
            return subprocess.run([sys.executable, str(script), name, *common, *args], capture_output=True, text=True, timeout=40)
        def wait_status(expected):
            deadline = time.monotonic() + 35
            while time.monotonic() < deadline:
                if (directory / "state.json").exists():
                    state = corpus.read_json(directory / "state.json")
                    if state["status"] in expected and not runtime.running(directory):
                        if sys.platform == "win32":
                            import _winapi
                            try:
                                handle = _winapi.OpenProcess(0x00100000, False, state["pid"])
                            except OSError:
                                pass
                            else:
                                try:
                                    self.assertEqual(_winapi.WaitForSingleObject(handle, 10000), 0)
                                finally:
                                    _winapi.CloseHandle(handle)
                        return state
                time.sleep(0.1)
            self.fail("Worker não chegou ao estado esperado.")
        try:
            started = command("start", "--execute", "--background")
            self.assertEqual(started.returncode, 0, started.stderr)
            self.assertTrue(runtime.running(directory))
            duplicate = command("resume", "--execute", "--background")
            self.assertNotEqual(duplicate.returncode, 0)
            command("pause")
            wait_status({"paused"})
            with Store(directory / "checkpoints.sqlite3") as store:
                before = store.records("simulation")
            self.assertGreater(len(before), 0)
            self.assertEqual(command("resume", "--execute", "--background").returncode, 0)
            command("stop")
            wait_status({"stopped"})
            self.assertEqual(command("resume", "--execute", "--background").returncode, 0)
            state = wait_status({"complete"})
            self.assertGreater(state["heartbeat"], 0)
            with Store(directory / "checkpoints.sqlite3") as store:
                self.assertEqual(len(store.records("simulation")), 80)
                self.assertTrue(all(store.get("simulation", k) == v for k, v in before.items()))
        finally:
            if runtime.running(directory):
                command("stop")
                wait_status({"stopped", "complete", "paused"})


if __name__ == "__main__":
    unittest.main()
