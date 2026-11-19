"""Worker independente, controlo cooperativo e proteções de recursos no Windows."""
from __future__ import annotations

import argparse
import ctypes
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import traceback
import uuid
from pathlib import Path

from . import config, data
from .corpus import read_json, save_json
from .optimization import DEFAULT_CONFIG, Search, candidates, doe_design, load_settings, samples
from .optimization_store import Store


class Interruption(BaseException):
    def __init__(self, status, reason):
        self.status, self.reason = status, reason
        super().__init__(reason)


class FinishRequested(Interruption):
    pass


class Lock:
    """Bloqueio do SO: a morte do processo liberta-o, sem confiar num PID antigo."""
    def __init__(self, path, create=True):
        self.path, self.create, self.stream = Path(path), create, None

    def __enter__(self):
        if self.create:
            self.path.parent.mkdir(parents=True, exist_ok=True)
        self.stream = self.path.open("a+b" if self.create else "r+b")
        if self.path.stat().st_size == 0:
            self.stream.write(b"0")
            self.stream.flush()
        self.stream.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(self.stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(self.stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            self.stream.close()
            self.stream = None
            raise RuntimeError("Já existe um processo a controlar esta campanha.") from None
        return self

    def __exit__(self, *args):
        if self.stream:
            self.stream.seek(0)
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(self.stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl
                fcntl.flock(self.stream, fcntl.LOCK_UN)
            self.stream.close()


def running(directory):
    path = Path(directory) / "worker.lock"
    if not path.exists():
        return False
    try:
        with Lock(path, create=False):
            return False
    except RuntimeError:
        return True


def on_ac_power():
    if os.name != "nt":
        return None
    class PowerStatus(ctypes.Structure):
        _fields_ = [("ACLineStatus", ctypes.c_byte), ("BatteryFlag", ctypes.c_byte),
                    ("BatteryLifePercent", ctypes.c_byte), ("SystemStatusFlag", ctypes.c_byte),
                    ("BatteryLifeTime", ctypes.c_ulong), ("BatteryFullLifeTime", ctypes.c_ulong)]
    value = PowerStatus()
    if not ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(value)):
        return None
    return {0: False, 1: True}.get(value.ACLineStatus)


def prevent_sleep(active):
    if os.name == "nt":
        if not ctypes.windll.kernel32.SetThreadExecutionState(0x80000001 if active else 0x80000000):
            raise OSError("Não foi possível atualizar o pedido temporário de suspensão do Windows.")


class Control:
    def __init__(self, directory, settings):
        self.directory, self.settings = Path(directory), settings
        self.mutex, self.closed = threading.RLock(), threading.Event()
        path = self.directory / "state.json"
        self.state = read_json(path) if path.exists() else {}
        self.elapsed = self.state.get("active_seconds", 0)
        self.started, self.last_resource_check = time.monotonic(), -float("inf")
        self.state.update(status="running", pid=os.getpid(), reason="", worker_exited=False,
                          finalizing=(self.directory / "selection.json").exists())
        self.thread = threading.Thread(target=self._heartbeat, daemon=True)

    def __enter__(self):
        prevent_sleep(True)
        self.update()
        self.thread.start()
        return self

    def update(self, **fields):
        with self.mutex:
            self.state.update(fields)
            self.state.update(heartbeat=time.time(), active_seconds=self.elapsed + time.monotonic() - self.started)
            save_json(self.directory / "state.json", self.state)

    def _heartbeat(self):
        while not self.closed.wait(5):
            self.update()

    def check(self):
        request_path = self.directory / "request.json"
        request = read_json(request_path).get("command") if request_path.exists() else None
        if request in {"pause", "stop"}:
            raise Interruption("paused" if request == "pause" else "stopped", "pedido manual: " + request)
        if request == "finalize" and not self.state.get("finalizing"):
            raise FinishRequested("finalizing", "finalização antecipada pedida")
        limit = self.settings["max_hours"]
        if limit and not self.state.get("finalizing") and self.elapsed + time.monotonic() - self.started >= limit * 3600:
            raise FinishRequested("finalizing", "limite de horas ativas atingido")
        if time.monotonic() - self.last_resource_check >= 5:
            self.last_resource_check = time.monotonic()
            if shutil.disk_usage(self.directory).free < self.settings["min_free_gib"] * 1024 ** 3:
                raise Interruption("paused_resources", "Espaço livre inferior ao mínimo configurado.")
            if self.settings["require_ac"] and on_ac_power() is not True:
                raise Interruption("paused_resources", "Alimentação elétrica ausente ou não verificável.")

    def __exit__(self, *args):
        self.closed.set()
        self.thread.join(timeout=10)
        try:
            self.update(worker_exited=True)
        finally:
            prevent_sleep(False)


def simulate(store, control):
    """Percurso offline para testar o processo real sem rede nem modelos."""
    for phase in ("indexação", "geração", "julgamento", "BERTScore_CPU"):
        control.update(phase=phase, total=20)
        for number in range(20):
            control.check()
            if store.get("simulation", f"{phase}-{number}") is None:
                time.sleep(0.15)
                store.put("simulation", f"{phase}-{number}", True)
            control.update(completed=number + 1)
    store.put("milestones", "complete", True)
    control.update(status="complete", reason="simulação offline concluída")


def worker(args, settings, directory):
    from .optimization_evaluation import Evaluator, prepare
    evaluator = search = None
    with Lock(directory / "worker.lock"), Control(directory, settings) as control, Store(directory / "checkpoints.sqlite3") as store:
        try:
            if args.simulate:
                simulate(store, control)
                return
            force_finalize = args.command == "finalize" or (settings["max_hours"] is not None and
                             control.elapsed >= settings["max_hours"] * 3600)
            if force_finalize:
                control.update(finalizing=True)
            control.check()
            manifest = prepare(args, settings, directory, control)
            evaluator = Evaluator(args, settings, directory, store, manifest, control)
            search = Search(settings, store, evaluator, directory, control)
            consecutive = 0
            previous_progress = store.connection.execute("SELECT COUNT(*) FROM records WHERE namespace IN ('inference','bertscore')").fetchone()[0]
            while True:
                try:
                    search.run(finalize=force_finalize)
                    break
                except FinishRequested as exc:
                    control.update(finalizing=True, reason=exc.reason)
                    search.finalize()
                    break
                except Exception as exc:
                    progress = store.connection.execute("SELECT COUNT(*) FROM records WHERE namespace IN ('inference','bertscore')").fetchone()[0]
                    consecutive = 1 if progress > previous_progress else consecutive + 1
                    previous_progress = progress
                    traceback.print_exc()
                    control.update(failures=consecutive, reason=f"{type(exc).__name__}: {exc}")
                    evaluator.release()
                    if consecutive >= settings["failure_limit"] or isinstance(exc, (ValueError, FileNotFoundError)):
                        raise
                    for _ in range(5):
                        control.check()
                        time.sleep(1)
        except FinishRequested as exc:
            control.update(status="paused_error", reason=exc.reason + "; ainda sem preparação/seleção confirmada")
        except Interruption as exc:
            control.update(status=exc.status, reason=exc.reason)
        except (Exception, KeyboardInterrupt) as exc:
            traceback.print_exc()
            control.update(status="paused_error", reason=f"{type(exc).__name__}: {exc}")
        finally:
            if search:
                search.close()
            if evaluator:
                try:
                    evaluator.release()
                except Exception as exc:
                    print(f"Aviso ao libertar modelo: {exc}", flush=True)


def parser():
    p = argparse.ArgumentParser(description="Otimização RAG por DOE e teste congelado.")
    p.add_argument("command", choices=["plan", "start", "status", "pause", "resume", "stop", "finalize", "summarize"])
    p.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    p.add_argument("--campaign")
    p.add_argument("--train", type=Path, default=config.TRAIN_PATH)
    p.add_argument("--test", type=Path, default=config.TEST_PATH)
    p.add_argument("--rag-dir", type=Path, default=config.ROOT_DIR / "artifacts" / "rag")
    p.add_argument("--output-dir", type=Path, default=config.RESULTS_DIR / "rag")
    p.add_argument("--execute", action="store_true", help="Autoriza recolha, modelos e escrita de resultados.")
    p.add_argument("--background", action="store_true", help="Processo independente com worker.log persistente.")
    p.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--simulate", action="store_true", help=argparse.SUPPRESS)
    return p


def invocation(args):
    return {key: str(getattr(args, key).resolve()) for key in ("config", "train", "test", "rag_dir", "output_dir")} | {
        "simulate": args.simulate}


def launch(args, settings, directory):
    directory.mkdir(parents=True, exist_ok=True)
    with Lock(directory / "launch.lock"):
        if running(directory):
            if args.command == "finalize":
                save_json(directory / "request.json", {"command": "finalize", "time": time.time()})
                print("Finalização solicitada; a chamada em curso será guardada.")
                return
            raise ValueError("Worker já ativo; usar status, pause ou stop.")
        record = directory / "invocation.json"
        if record.exists() and read_json(record) != invocation(args):
            raise ValueError("Caminhos/modo diferentes dos usados no arranque; repetir os argumentos originais.")
        if args.command == "start" and record.exists():
            raise ValueError("Campanha já iniciada; usar resume ou outro --campaign.")
        if args.command in {"resume", "finalize"} and not record.exists():
            raise ValueError("Campanha inexistente; usar start.")
        state_path = directory / "state.json"
        state = read_json(state_path) if state_path.exists() else {}
        if state.get("status") == "complete":
            print("Campanha já concluída; nenhuma inferência repetida.")
            return
        save_json(record, invocation(args))
        save_json(directory / "request.json", {"command": None})
        token = uuid.uuid4().hex
        save_json(state_path, {**state, "status": "starting", "run_token": token, "worker_exited": False})
        if args.background:
            command = [sys.executable, "-u", str(config.ROOT_DIR / "scripts" / "rag_optimize.py"), args.command,
                       "--execute", "--worker", "--campaign", settings["campaign"]]
            for key in ("config", "train", "test", "rag_dir", "output_dir"):
                command.extend(["--" + key.replace("_", "-"), str(getattr(args, key).resolve())])
            if args.simulate:
                command.append("--simulate")
            options = {"creationflags": subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP} if os.name == "nt" else {"start_new_session": True}
            with (directory / "worker.log").open("ab", buffering=0) as log:
                process = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=log, stderr=log,
                                           cwd=config.ROOT_DIR, close_fds=True, **options)
            for _ in range(100):
                if running(directory) or process.poll() is not None:
                    break
                time.sleep(0.1)
            print(json.dumps({"pid": process.pid, "worker_lock": running(directory), "directory": str(directory)}, ensure_ascii=False))
            return
        # A exclusão do lançamento fica ativa até o worker adquirir o seu bloqueio.
        worker(args, settings, directory)


def main(argv=None):
    args = parser().parse_args(argv)
    settings = load_settings(args.config, args.campaign)
    directory = args.output_dir.resolve() / settings["campaign"]
    if args.command == "plan":
        train = data.load_data(args.train, args.test, "train")
        sample = samples(train, settings)
        print(json.dumps({"campaign": settings["campaign"], "directory": str(directory),
                          "candidates_per_model": len(candidates(settings)), "doe_points": len(doe_design(settings)),
                          "models": settings["models"], "questions": {k: len(v) for k, v in sample.items()},
                          "pilot_generations_max": len(sample["pilot"]) * len(settings["models"]) * 2,
                          "max_hours": settings["max_hours"],
                          "full_confirmations": settings["initial_promotions"],
                          "note": "Sem rede, modelos ou escrita; duração só estimada após piloto."}, ensure_ascii=False, indent=2))
        return
    if args.command == "status":
        path = directory / "state.json"
        state = read_json(path) if path.exists() else {"status": "not_started"}
        state["worker_lock"] = running(directory)
        state["heartbeat_age_seconds"] = time.time() - state["heartbeat"] if "heartbeat" in state else None
        print(json.dumps(state, ensure_ascii=False, indent=2))
        return
    if args.command in {"pause", "stop"}:
        if not directory.exists():
            raise ValueError("Campanha inexistente.")
        save_json(directory / "request.json", {"command": args.command, "time": time.time()})
        print("Pedido guardado; será respeitado entre operações, sem interromper a chamada em curso.")
        return
    if args.command == "summarize":
        if running(directory):
            raise ValueError("Pausar o worker antes de regenerar exports; os checkpoints permanecem disponíveis.")
        if not (directory / "checkpoints.sqlite3").exists():
            raise ValueError("Campanha sem checkpoints.")
        from .optimization_reporting import summarize
        with Lock(directory / "launch.lock"), Lock(directory / "worker.lock"), Store(directory / "checkpoints.sqlite3") as store:
            summarize(directory, store, final=bool(store.get("milestones", "complete")))
        return
    if not args.execute:
        raise ValueError("É obrigatório --execute para recolher documentos e chamar modelos.")
    if args.worker:
        worker(args, settings, directory)
    else:
        launch(args, settings, directory)
