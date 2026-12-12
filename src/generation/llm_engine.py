"""Direct HTTP client for local Ollama inference optimized for 8 GB RAM CPU execution."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

import requests

from src.utils.logging_config import get_logger

logger = get_logger("generation.llm_engine")


class LLMError(Exception):
    """Base exception for local LLM engine failures."""


class LLMConnectionError(LLMError):
    """Raised when the Ollama HTTP server cannot be reached."""


class LLMModelUnavailableError(LLMError):
    """Raised when the configured Ollama model is not installed locally."""


class LLMTimeoutError(LLMError):
    """Raised when an Ollama generation request exceeds the configured timeout."""


class LLMGenerationError(LLMError):
    """Raised when Ollama returns an unexpected HTTP or response payload error."""


@dataclass(slots=True)
class OllamaHealthStatus:
    """Health check diagnostics for local Ollama server and target model."""

    available: bool
    base_url: str
    models: list[str]
    target_model: str
    target_model_available: bool
    message: str


@dataclass(slots=True)
class LLMGenerationResult:
    """Structured output and performance metrics from an Ollama generation call."""

    text: str
    model: str
    latency_ms: float
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_duration_ms: float | None = None
    raw_response: dict[str, Any] = field(default_factory=dict)


class OllamaLLMEngine:
    """Reusable HTTP client wrapping Ollama /api/tags and /api/chat endpoints."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:11434",
        model: str = "qwen2.5:3b",
        temperature: float = 0.1,
        top_p: float = 0.9,
        num_predict: int = 512,
        num_ctx: int = 2048,
        timeout_seconds: int = 120,
        keep_alive: str = "5m",
        session: requests.Session | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.temperature = temperature
        self.top_p = top_p
        self.num_predict = num_predict
        self.num_ctx = num_ctx
        self.timeout_seconds = timeout_seconds
        self.keep_alive = keep_alive
        self._session = session or requests.Session()

    @staticmethod
    def _model_matches(target: str, available_models: list[str]) -> bool:
        if target in available_models:
            return True
        if ":" not in target and f"{target}:latest" in available_models:
            return True
        return False

    def check_health(self, model: str | None = None, timeout: float = 5.0) -> OllamaHealthStatus:
        """Verify Ollama HTTP server reachability and whether target model is installed."""
        target = model or self.model
        url = f"{self.base_url}/api/tags"
        try:
            response = self._session.get(url, timeout=timeout)
            response.raise_for_status()
            payload = response.json()
        except requests.Timeout as err:
            msg = f"Ollama health check timed out at {self.base_url} after {timeout}s."
            logger.warning(msg)
            return OllamaHealthStatus(
                available=False,
                base_url=self.base_url,
                models=[],
                target_model=target,
                target_model_available=False,
                message=msg,
            )
        except requests.ConnectionError:
            msg = (
                f"Ollama server is unreachable at {self.base_url}. "
                "Start it locally with 'ollama serve' before running generation."
            )
            logger.warning(msg)
            return OllamaHealthStatus(
                available=False,
                base_url=self.base_url,
                models=[],
                target_model=target,
                target_model_available=False,
                message=msg,
            )
        except requests.RequestException as err:
            msg = f"Ollama health check failed ({type(err).__name__}: {err})."
            logger.warning(msg)
            return OllamaHealthStatus(
                available=False,
                base_url=self.base_url,
                models=[],
                target_model=target,
                target_model_available=False,
                message=msg,
            )
        except ValueError as err:
            msg = f"Ollama returned invalid JSON from {url}: {err}"
            return OllamaHealthStatus(
                available=False,
                base_url=self.base_url,
                models=[],
                target_model=target,
                target_model_available=False,
                message=msg,
            )

        raw_models = payload.get("models") or []
        names = [str(m.get("name", "")) for m in raw_models if m.get("name")]
        model_ok = self._model_matches(target, names)
        if model_ok:
            msg = f"Ollama online at {self.base_url}; model '{target}' is available."
        else:
            msg = (
                f"Ollama is online at {self.base_url}, but model '{target}' is not installed. "
                f"Available models: {', '.join(names) or 'none'}. Run 'ollama pull {target}'."
            )

        return OllamaHealthStatus(
            available=True,
            base_url=self.base_url,
            models=names,
            target_model=target,
            target_model_available=model_ok,
            message=msg,
        )

    def is_model_available(self, model: str | None = None) -> bool:
        """Return True if Ollama is reachable and the target model is installed."""
        status = self.check_health(model=model)
        return status.available and status.target_model_available

    def generate(
        self,
        prompt: str = "",
        system_prompt: str | None = None,
        messages: list[dict[str, str]] | None = None,
        temperature: float | None = None,
        top_p: float | None = None,
        num_predict: int | None = None,
        num_ctx: int | None = None,
        model: str | None = None,
        timeout_seconds: int | None = None,
    ) -> LLMGenerationResult:
        """Invoke Ollama /api/chat with conservative defaults and structured error handling."""
        target_model = model or self.model
        timeout = timeout_seconds or self.timeout_seconds

        chat_messages: list[dict[str, str]] = []
        if messages is not None:
            chat_messages.extend(messages)
        else:
            if system_prompt:
                chat_messages.append({"role": "system", "content": system_prompt})
            if prompt:
                chat_messages.append({"role": "user", "content": prompt})

        if not chat_messages:
            raise ValueError("Either 'prompt' or non-empty 'messages' must be provided.")

        payload: dict[str, Any] = {
            "model": target_model,
            "messages": chat_messages,
            "stream": False,
            "keep_alive": self.keep_alive,
            "options": {
                "temperature": self.temperature if temperature is None else temperature,
                "top_p": self.top_p if top_p is None else top_p,
                "num_predict": self.num_predict if num_predict is None else num_predict,
                "num_ctx": self.num_ctx if num_ctx is None else num_ctx,
            },
        }

        url = f"{self.base_url}/api/chat"
        start = time.perf_counter()
        try:
            response = self._session.post(url, json=payload, timeout=timeout)
        except requests.Timeout as err:
            raise LLMTimeoutError(
                f"Ollama request to '{target_model}' timed out after {timeout}s. "
                "Consider reducing num_ctx/num_predict or waiting for CPU load to drop."
            ) from err
        except requests.ConnectionError as err:
            raise LLMConnectionError(
                f"Could not connect to Ollama at {self.base_url}. "
                "Ensure 'ollama serve' is running locally."
            ) from err
        except requests.RequestException as err:
            raise LLMGenerationError(
                f"HTTP error while communicating with Ollama ({type(err).__name__}: {err})."
            ) from err

        elapsed_ms = round((time.perf_counter() - start) * 1000, 2)

        if response.status_code == 404:
            detail = self._extract_error_detail(response)
            raise LLMModelUnavailableError(
                f"Model '{target_model}' is unavailable in Ollama ({detail}). "
                f"Install it with: ollama pull {target_model}"
            )
        if response.status_code >= 400:
            detail = self._extract_error_detail(response)
            if "not found" in detail.lower():
                raise LLMModelUnavailableError(
                    f"Model '{target_model}' not found in Ollama ({detail}). "
                    f"Run: ollama pull {target_model}"
                )
            raise LLMGenerationError(
                f"Ollama returned HTTP {response.status_code}: {detail}"
            )

        try:
            data = response.json()
        except ValueError as err:
            raise LLMGenerationError(f"Ollama returned non-JSON response: {err}") from err

        if data.get("error"):
            err_msg = str(data["error"])
            if "not found" in err_msg.lower():
                raise LLMModelUnavailableError(
                    f"Model '{target_model}' not found in Ollama ({err_msg})."
                )
            raise LLMGenerationError(f"Ollama error: {err_msg}")

        message_obj = data.get("message") or {}
        content = str(message_obj.get("content", "") or data.get("response", "")).strip()
        if not content:
            raise LLMGenerationError("Ollama returned an empty response body.")

        total_ns = data.get("total_duration")
        total_duration_ms = round(float(total_ns) / 1_000_000.0, 2) if total_ns else None

        return LLMGenerationResult(
            text=content,
            model=str(data.get("model", target_model)),
            latency_ms=elapsed_ms,
            prompt_tokens=data.get("prompt_eval_count"),
            completion_tokens=data.get("eval_count"),
            total_duration_ms=total_duration_ms,
            raw_response=data,
        )

    @staticmethod
    def _extract_error_detail(response: requests.Response) -> str:
        try:
            body = response.json()
            if isinstance(body, dict) and body.get("error"):
                return str(body["error"])
        except Exception:
            pass
        return (response.text or response.reason or "Unknown error").strip()
