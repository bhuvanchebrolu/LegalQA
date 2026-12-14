"""
Provider-independent local LLM generation interface and Ollama provider
for the AILQA reproduction.

Uses only the local Ollama HTTP endpoint (default http://localhost:11434).
Never calls external inference APIs and never logs credentials or secrets.
"""

from __future__ import annotations

import abc
import json
import socket
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


DEFAULT_OLLAMA_BASE_URL = "http://localhost:11434"
DEFAULT_PLANNED_MODEL = "qwen3:4b"
DEFAULT_TEMPERATURE = 0.0
DEFAULT_MAX_OUTPUT_TOKENS = 1024
DEFAULT_TIMEOUT_SEC = 180.0


class LLMProviderError(RuntimeError):
    """Base exception for LLM provider errors."""


class OllamaConnectionError(LLMProviderError):
    """Raised when the local Ollama service cannot be reached."""


class OllamaTimeoutError(LLMProviderError):
    """Raised when an Ollama request exceeds the configured timeout."""


class OllamaModelNotFoundError(LLMProviderError):
    """Raised when the requested model is not available locally in Ollama."""


class OllamaMalformedResponseError(LLMProviderError):
    """Raised when Ollama returns malformed JSON or missing expected fields."""


@dataclass(frozen=True)
class GenerationConfig:
    model_name: str = DEFAULT_PLANNED_MODEL
    temperature: float = DEFAULT_TEMPERATURE
    max_output_tokens: int = DEFAULT_MAX_OUTPUT_TOKENS
    timeout_sec: float = DEFAULT_TIMEOUT_SEC


@dataclass
class GenerationResult:
    text: str
    model_name: str
    model_digest: Optional[str] = None
    elapsed_sec: float = 0.0
    prompt_eval_count: Optional[int] = None
    eval_count: Optional[int] = None
    done_reason: Optional[str] = None
    thinking_present: bool = False
    thinking_char_count: int = 0
    raw_metadata: Dict[str, Any] = field(default_factory=dict)


class LLMProvider(abc.ABC):
    """Abstract provider-independent interface for local text generation."""

    @abc.abstractmethod
    def check_model_available(self, model_name: str) -> Dict[str, Any]:
        """Return model metadata (including digest if available) or raise if unavailable."""

    @abc.abstractmethod
    def generate(self, prompt: str, config: GenerationConfig) -> GenerationResult:
        """Generate text for `prompt` under `config`."""


class OllamaProvider(LLMProvider):
    """Local Ollama HTTP provider using Python standard library `urllib.request`."""

    def __init__(
        self,
        base_url: str = DEFAULT_OLLAMA_BASE_URL,
        timeout_sec: float = DEFAULT_TIMEOUT_SEC,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout_sec = timeout_sec

    def _http_json(
        self,
        path: str,
        payload: Optional[Dict[str, Any]] = None,
        timeout_sec: Optional[float] = None,
    ) -> Dict[str, Any]:
        url = f"{self.base_url}{path}"
        eff_timeout = timeout_sec if timeout_sec is not None else self.timeout_sec

        if payload is not None:
            data = json.dumps(payload).encode("utf-8")
            req = urllib.request.Request(
                url,
                data=data,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
        else:
            req = urllib.request.Request(url, method="GET")

        try:
            with urllib.request.urlopen(req, timeout=eff_timeout) as resp:
                raw_bytes = resp.read()
        except urllib.error.HTTPError as exc:
            body = ""
            try:
                body = exc.read().decode("utf-8", errors="replace")[:300]
            except Exception:
                pass
            if exc.code == 404:
                raise OllamaModelNotFoundError(
                    f"Ollama returned HTTP 404 for {path}: {body}"
                ) from exc
            raise LLMProviderError(
                f"Ollama HTTP {exc.code} for {path}: {body}"
            ) from exc
        except (TimeoutError, socket.timeout) as exc:
            raise OllamaTimeoutError(
                f"Ollama request to {url} timed out after {eff_timeout}s."
            ) from exc
        except urllib.error.URLError as exc:
            if isinstance(exc.reason, (TimeoutError, socket.timeout)):
                raise OllamaTimeoutError(
                    f"Ollama request to {url} timed out after {eff_timeout}s."
                ) from exc
            raise OllamaConnectionError(
                f"Could not connect to Ollama at {self.base_url}: {exc.reason}"
            ) from exc

        try:
            parsed = json.loads(raw_bytes.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise OllamaMalformedResponseError(
                f"Malformed JSON response from Ollama at {url}: {exc}"
            ) from exc

        if not isinstance(parsed, dict):
            raise OllamaMalformedResponseError(
                f"Expected JSON object from Ollama at {url}, got {type(parsed).__name__}"
            )
        return parsed

    def list_local_models(self) -> List[Dict[str, Any]]:
        data = self._http_json("/api/tags", payload=None, timeout_sec=min(self.timeout_sec, 15.0))
        models = data.get("models")
        if not isinstance(models, list):
            raise OllamaMalformedResponseError("Missing 'models' list in /api/tags response.")
        return models

    def check_model_available(self, model_name: str) -> Dict[str, Any]:
        models = self.list_local_models()
        for entry in models:
            name = str(entry.get("name", ""))
            model_id = str(entry.get("model", ""))
            if model_name in (name, model_id) or name == f"{model_name}:latest":
                return {
                    "available": True,
                    "name": name or model_name,
                    "digest": entry.get("digest"),
                    "size": entry.get("size"),
                }
        available_names = [str(m.get("name", "")) for m in models]
        raise OllamaModelNotFoundError(
            f"Model '{model_name}' is not installed locally in Ollama. "
            f"Available local models: {available_names}"
        )

    def generate(self, prompt: str, config: GenerationConfig) -> GenerationResult:
        model_info = self.check_model_available(config.model_name)
        payload = {
            "model": config.model_name,
            "messages": [{"role": "user", "content": prompt}],
            "stream": False,
            "options": {
                "temperature": float(config.temperature),
                "num_predict": int(config.max_output_tokens),
            },
        }
        t0 = time.perf_counter()
        resp = self._http_json(
            "/api/chat",
            payload=payload,
            timeout_sec=config.timeout_sec,
        )
        elapsed = round(time.perf_counter() - t0, 3)

        msg = resp.get("message")
        if not isinstance(msg, dict) or "content" not in msg or not isinstance(msg["content"], str):
            raise OllamaMalformedResponseError(
                f"Missing or invalid 'message.content' in Ollama /api/chat output: {list(resp.keys())}"
            )

        thinking_raw = msg.get("thinking")
        thinking_present = isinstance(thinking_raw, str) and len(thinking_raw) > 0
        thinking_len = len(thinking_raw) if isinstance(thinking_raw, str) else 0

        text = msg["content"].strip()
        if not text:
            raise OllamaMalformedResponseError(
                f"Ollama returned an empty final answer for model '{config.model_name}' "
                f"(thinking_present={thinking_present}, done_reason={resp.get('done_reason')})."
            )

        return GenerationResult(
            text=text,
            model_name=str(resp.get("model", config.model_name)),
            model_digest=model_info.get("digest"),
            elapsed_sec=elapsed,
            prompt_eval_count=resp.get("prompt_eval_count"),
            eval_count=resp.get("eval_count"),
            done_reason=resp.get("done_reason"),
            thinking_present=thinking_present,
            thinking_char_count=thinking_len,
            raw_metadata={
                "total_duration": resp.get("total_duration"),
                "load_duration": resp.get("load_duration"),
                "eval_duration": resp.get("eval_duration"),
            },
        )
