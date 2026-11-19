"""Cliente mínimo para a API do Ollama."""
import logging
import math
import time

import requests

from . import config

logger = logging.getLogger(__name__)


def model_digests(models: list[str]) -> dict[str, str]:
    """Identifica as versões exatas dos modelos instalados no Ollama."""
    response = requests.get(f"{config.OLLAMA_URL}/api/tags", timeout=15)
    response.raise_for_status()
    installed = {item.get("name", item.get("model")): item.get("digest")
                 for item in response.json().get("models", [])}
    missing = [name for name in models if not installed.get(name)]
    if missing:
        raise ValueError(f"Modelos não encontrados no Ollama ou sem digest: {', '.join(missing)}")
    return {name: installed[name] for name in sorted(set(models))}


def chat(model: str, messages: list, max_tokens: int = config.GEN_MAX_TOKENS,
         *, num_ctx: int | None = None, return_metadata=False, format=None,
         keep_alive=None, control=None):
    payload = {
        "model": model,
        "messages": messages,
        "stream": False,
        "options": {
            "temperature": config.TEMPERATURE,
            "seed": config.SEED,
            "num_predict": max_tokens,
        },
    }

    if num_ctx is not None:
        payload["options"]["num_ctx"] = num_ctx
    if format is not None:
        payload["format"] = format
    if keep_alive is not None:
        payload["keep_alive"] = keep_alive
    started = time.perf_counter()
    for attempt in range(1, config.HTTP_MAX_ATTEMPTS + 1):
        if control:
            control()
        try:
            response = requests.post(
                f"{config.OLLAMA_URL}/api/chat",
                json=payload,
                timeout=config.REQUEST_TIMEOUT,
            )
            response.raise_for_status()
            result = response.json()
            text = result["message"]["content"].strip()
            if return_metadata:
                return {"text": text, "generation_seconds": time.perf_counter() - started,
                        **{key: result.get(key) for key in ("prompt_eval_count", "eval_count", "total_duration",
                                                           "load_duration", "eval_duration", "done_reason")}}
            return text
        except requests.exceptions.HTTPError as error:
            status = error.response.status_code if error.response is not None else None
            if (
                status not in config.RETRYABLE_HTTP_STATUSES
                or attempt == config.HTTP_MAX_ATTEMPTS
            ):
                raise
            logger.warning(
                "Ollama respondeu HTTP %s; nova tentativa %d/%d.",
                status,
                attempt + 1,
                config.HTTP_MAX_ATTEMPTS,
            )
        except (
            requests.exceptions.ConnectionError,
            requests.exceptions.Timeout,
        ) as error:
            if attempt == config.HTTP_MAX_ATTEMPTS:
                raise
            logger.warning(
                "Falha temporária na comunicação com Ollama (%s); "
                "nova tentativa %d/%d.",
                error,
                attempt + 1,
                config.HTTP_MAX_ATTEMPTS,
            )

        time.sleep(config.HTTP_RETRY_BACKOFF_SECONDS * 2 ** (attempt - 1))

    raise RuntimeError("A chamada ao Ollama terminou sem resposta.")


def embed(texts: list[str], model: str, *, control=None) -> list[list[float]]:
    """Embeddings locais; recusa truncagem silenciosa e vetores inválidos."""
    for attempt in range(1, config.HTTP_MAX_ATTEMPTS + 1):
        if control:
            control()
        try:
            response = requests.post(f"{config.OLLAMA_URL}/api/embed",
                                     json={"model": model, "input": texts, "truncate": False},
                                     timeout=config.REQUEST_TIMEOUT)
            response.raise_for_status()
            vectors = response.json()["embeddings"]
            if (len(vectors) != len(texts) or not vectors or not vectors[0]
                    or any(len(v) != len(vectors[0]) or not all(math.isfinite(x) for x in v)
                           or not any(x != 0 for x in v) for v in vectors)):
                raise ValueError("Resposta de embeddings inválida.")
            return vectors
        except (requests.ConnectionError, requests.Timeout, requests.HTTPError) as exc:
            status = exc.response.status_code if getattr(exc, "response", None) is not None else None
            if attempt == config.HTTP_MAX_ATTEMPTS or (status is not None and status not in config.RETRYABLE_HTTP_STATUSES):
                raise
            time.sleep(config.HTTP_RETRY_BACKOFF_SECONDS * 2 ** (attempt - 1))
    raise RuntimeError("Ollama não devolveu embeddings.")


def resident_models():
    response = requests.get(f"{config.OLLAMA_URL}/api/ps", timeout=15)
    response.raise_for_status()
    return {item["name"] for item in response.json().get("models", [])}


def unload(model):
    """Liberta apenas o modelo indicado pelo proprietário da fase atual."""
    response = requests.post(f"{config.OLLAMA_URL}/api/generate",
                             json={"model": model, "keep_alive": 0, "stream": False}, timeout=30)
    response.raise_for_status()
