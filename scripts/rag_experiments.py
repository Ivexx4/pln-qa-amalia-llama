#!/usr/bin/env python3
r"""Bateria RAG: plan, prepare, run, summarize, select e avaliação da recuperação.

Exemplos PowerShell, a partir da raiz do projeto:
    .\.venv\Scripts\python.exe scripts\rag_experiments.py plan --profile pilot
    .\.venv\Scripts\python.exe scripts\rag_experiments.py prepare
    .\.venv\Scripts\python.exe scripts\rag_experiments.py run --profile pilot --execute
    .\.venv\Scripts\python.exe scripts\rag_experiments.py run --split train --execute
    .\.venv\Scripts\python.exe scripts\rag_experiments.py summarize --split train
    .\.venv\Scripts\python.exe scripts\rag_experiments.py select
    .\.venv\Scripts\python.exe scripts\rag_experiments.py run --split test --execute
    .\.venv\Scripts\python.exe scripts\rag_experiments.py summarize --split test
    .\.venv\Scripts\python.exe scripts\rag_experiments.py export-retrieval
    .\.venv\Scripts\python.exe scripts\rag_experiments.py score-retrieval

Editar configs/rag_sources.json antes de prepare. O campo local_source_example é
apenas um exemplo: copiar para sources e indicar um ficheiro autorizado existente.
O corpus é congelado na preparação. Para alterar fontes/código/configuração após
prepare, escolher outro --suite e usar esse nome nos comandos seguintes.
Não há recolha automática durante run. Sem --execute, run só apresenta o plano.
As fontes combinam português e inglês; bge-m3 permite recuperação multilingue.
Falhas HTTP, restrições de robots.txt e extração insuficiente são registadas;
corrigir/adicionar fontes e repetir prepare antes de executar experiências.
"""
import sys
from pathlib import Path

# O comando plan não deve escrever sequer bytecode dos módulos importados.
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from qa_pipeline.experiments import main

if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, KeyError) as error:
        raise SystemExit(f"Erro: {error}") from error
