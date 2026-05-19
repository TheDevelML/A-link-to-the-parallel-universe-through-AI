"""
AI Commentator v3.0
llm/llm_client.py

Purpose:
    Call the configured text LLM service and return generated assistant text.

Why this exists:
    The reply engine should not know KoboldCPP/OpenAI-compatible HTTP details.
    This client owns the request format, timeout handling, response extraction,
    basic cleanup, service health checks, and latency logging.

Current target:
    KoboldCPP's OpenAI-compatible /v1/chat/completions endpoint.

Design principle:
    The LLM client generates text. It does not decide whether the assistant
    should respond, what profile is active, or how TTS should play audio.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional
import re
import time

import requests

from diagnostics.logger import LatencyTimer


class LLMClientError(Exception):
    """Raised when the LLM client cannot complete a request."""


@dataclass(frozen=True)
class LLMClientSettings:
    """Settings for the LLM HTTP client."""

    enabled: bool = True
    provider: str = "koboldcpp_openai_compatible"
    url: str = "http://localhost:5001/v1/chat/completions"
    model: str = "koboldcpp"
    timeout_seconds: float = 45.0
    max_tokens: int = 90
    temperature: float = 0.8
    repetition_penalty: float = 1.1
    stream: bool = False
    hardware_target: str = "auto"


@dataclass(frozen=True)
class LLMMessage:
    """A normalized chat message."""

    role: str
    content: str

    def to_dict(self) -> Dict[str, str]:
        return {"role": self.role, "content": self.content}


@dataclass(frozen=True)
class LLMRequest:
    """A single LLM generation request."""

    messages: List[LLMMessage]
    request_reason: str = "unspecified"
    parent_event_id: str = ""
    priority: int = 2
    max_tokens: Optional[int] = None
    temperature: Optional[float] = None


@dataclass(frozen=True)
class LLMResponse:
    """Generated text and metadata from the LLM service."""

    text: str
    raw_text: str
    duration_seconds: float
    model: str
    provider: str
    request_reason: str
    parent_event_id: str = ""
    usage: Dict[str, Any] | None = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "text": self.text,
            "raw_text": self.raw_text,
            "duration_seconds": self.duration_seconds,
            "model": self.model,
            "provider": self.provider,
            "request_reason": self.request_reason,
            "parent_event_id": self.parent_event_id,
            "usage": self.usage or {},
        }


class LLMClient:
    """HTTP client for OpenAI-compatible text chat completion services."""

    def __init__(self, settings: LLMClientSettings, logger: Optional[object] = None) -> None:
        self.settings = settings
        self.logger = logger
        self.requests_started = 0
        self.requests_succeeded = 0
        self.requests_failed = 0
        self.last_error = ""

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def generate(
        self,
        messages: List[LLMMessage],
        request_reason: str = "unspecified",
        parent_event_id: str = "",
        priority: int = 2,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
    ) -> LLMResponse:
        """Generate a response from chat messages."""

        if not self.settings.enabled:
            raise LLMClientError("LLM service is disabled by config.")

        if not messages:
            raise LLMClientError("LLM request requires at least one message.")

        request = LLMRequest(
            messages=messages,
            request_reason=request_reason,
            parent_event_id=parent_event_id,
            priority=priority,
            max_tokens=max_tokens,
            temperature=temperature,
        )
        return self._send_request(request)

    def check_health(self) -> bool:
        """
        Best-effort service health check.

        KoboldCPP's OpenAI-compatible endpoint may not support GET on the chat
        URL, so this checks the base service URL when possible.
        """

        base_url = self.settings.url.split("/v1/")[0]
        try:
            response = requests.get(base_url, timeout=5)
            ok = response.status_code < 500
            self._log_service_check(ok=ok, status_code=response.status_code, base_url=base_url)
            return ok
        except Exception as error:  # noqa: BLE001
            self.last_error = str(error)
            self._log_service_check(ok=False, error=str(error), base_url=base_url)
            return False

    def stats(self) -> Dict[str, Any]:
        return {
            "provider": self.settings.provider,
            "model": self.settings.model,
            "url": self.settings.url,
            "hardware_target": self.settings.hardware_target,
            "requests_started": self.requests_started,
            "requests_succeeded": self.requests_succeeded,
            "requests_failed": self.requests_failed,
            "last_error": self.last_error,
        }

    # ------------------------------------------------------------------
    # Request implementation
    # ------------------------------------------------------------------

    def _send_request(self, request: LLMRequest) -> LLMResponse:
        timer = LatencyTimer("llm_request")
        self.requests_started += 1

        self._log_info(
            "LLM",
            "LLM request started",
            model=self.settings.model,
            provider=self.settings.provider,
            reason=request.request_reason,
            priority=request.priority,
            parent_event_id=request.parent_event_id,
        )

        payload = self._build_payload(request)

        try:
            timer.mark("payload_built")
            response = requests.post(
                self.settings.url,
                json=payload,
                timeout=self.settings.timeout_seconds,
            )
            timer.mark("http_response")
            response.raise_for_status()

            data = response.json()
            raw_text = extract_chat_completion_text(data)
            timer.mark("text_extracted")

            cleaned_text = clean_llm_reply(raw_text)
            timer.mark("cleaned")

            duration = timer.elapsed_ms() / 1000.0
            self.requests_succeeded += 1

            llm_response = LLMResponse(
                text=cleaned_text,
                raw_text=raw_text,
                duration_seconds=duration,
                model=self.settings.model,
                provider=self.settings.provider,
                request_reason=request.request_reason,
                parent_event_id=request.parent_event_id,
                usage=data.get("usage") if isinstance(data.get("usage"), dict) else {},
            )

            self._log_info(
                "LLM",
                "LLM request finished",
                duration_seconds=round(duration, 3),
                text=cleaned_text,
            )
            self._log_latency("llm_request", timer, response=llm_response.to_dict())
            return llm_response

        except Exception as error:  # noqa: BLE001
            timer.mark("failed")
            self.requests_failed += 1
            self.last_error = str(error)
            self._log_exception(
                "LLM",
                "LLM request failed",
                error,
                reason=request.request_reason,
                model=self.settings.model,
                url=self.settings.url,
            )
            self._log_latency("llm_request_failed", timer, error=str(error))
            raise LLMClientError(str(error)) from error

    def _build_payload(self, request: LLMRequest) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "model": self.settings.model,
            "messages": [message.to_dict() for message in request.messages],
            "max_tokens": int(request.max_tokens or self.settings.max_tokens),
            "temperature": float(request.temperature if request.temperature is not None else self.settings.temperature),
            "stream": bool(self.settings.stream),
        }

        # KoboldCPP accepts many OpenAI-compatible fields, but not every backend
        # supports every sampler. Include repetition_penalty because it is useful
        # for roleplay models and harmless for compatible backends.
        if self.settings.repetition_penalty:
            payload["repetition_penalty"] = self.settings.repetition_penalty

        return payload

    # ------------------------------------------------------------------
    # Logging helpers
    # ------------------------------------------------------------------

    def _log_info(self, component: str, message: str, **fields: Any) -> None:
        if self.logger is not None and hasattr(self.logger, "info"):
            self.logger.info(component, message, **fields)

    def _log_exception(self, component: str, message: str, error: BaseException, **fields: Any) -> None:
        if self.logger is not None and hasattr(self.logger, "exception"):
            self.logger.exception(component, message, error, **fields)
        elif self.logger is not None and hasattr(self.logger, "error"):
            self.logger.error(component, f"{message}: {error}", **fields)

    def _log_latency(self, event_name: str, timer: LatencyTimer, **fields: Any) -> None:
        if self.logger is not None and hasattr(self.logger, "latency"):
            self.logger.latency(event_name, timer, **fields)

    def _log_service_check(self, ok: bool, **fields: Any) -> None:
        if self.logger is not None and hasattr(self.logger, "service_check"):
            self.logger.service_check("llm", ok=ok, **fields)


# ---------------------------------------------------------------------------
# Response extraction and cleanup
# ---------------------------------------------------------------------------


def extract_chat_completion_text(data: Dict[str, Any]) -> str:
    """Extract assistant text from an OpenAI-compatible chat completion response."""

    choices = data.get("choices")
    if not isinstance(choices, list) or not choices:
        raise LLMClientError("LLM response missing choices.")

    first = choices[0]
    if not isinstance(first, dict):
        raise LLMClientError("LLM response choice is not an object.")

    message = first.get("message")
    if isinstance(message, dict):
        content = message.get("content")
        if isinstance(content, str):
            return content.strip()

        if isinstance(content, list):
            parts: List[str] = []
            for item in content:
                if isinstance(item, dict) and isinstance(item.get("text"), str):
                    parts.append(item["text"])
            if parts:
                return "\n".join(parts).strip()

    text = first.get("text")
    if isinstance(text, str):
        return text.strip()

    raise LLMClientError("Could not extract text from LLM response.")


def clean_llm_reply(text: str) -> str:
    """
    Clean common roleplay/model artifacts while preserving character voice.

    This intentionally stays conservative. Stronger style rules live in the
    character prompt and reply engine.
    """

    cleaned = str(text or "").strip()

    # Remove markdown/code fences if a model accidentally wraps a reply.
    cleaned = re.sub(r"^```(?:text)?\s*", "", cleaned, flags=re.IGNORECASE).strip()
    cleaned = re.sub(r"\s*```$", "", cleaned).strip()

    # Remove common assistant prefixes.
    cleaned = re.sub(r"^(assistant|character|reply|response)\s*:\s*", "", cleaned, flags=re.IGNORECASE).strip()

    # Remove bracketed/asterisk stage directions at the start/end.
    cleaned = re.sub(r"^\*[^*]{0,120}\*\s*", "", cleaned).strip()
    cleaned = re.sub(r"\s*\*[^*]{0,120}\*$", "", cleaned).strip()
    cleaned = re.sub(r"^\[[^\]]{0,120}\]\s*", "", cleaned).strip()
    cleaned = re.sub(r"\s*\[[^\]]{0,120}\]$", "", cleaned).strip()

    # Collapse whitespace.
    cleaned = re.sub(r"\s+", " ", cleaned).strip()

    # Guard against empty output after cleanup.
    return cleaned or "I got nothing clean out of that one."


# ---------------------------------------------------------------------------
# Construction from config
# ---------------------------------------------------------------------------


def llm_settings_from_config(config: Any) -> LLMClientSettings:
    service = config.service("llm") if hasattr(config, "service") else None
    raw = service.raw if service is not None else {}

    return LLMClientSettings(
        enabled=bool(raw.get("enabled", True)),
        provider=str(raw.get("provider", "koboldcpp_openai_compatible")),
        url=str(raw.get("url", "http://localhost:5001/v1/chat/completions")),
        model=str(raw.get("model", "koboldcpp")),
        timeout_seconds=float(raw.get("timeout_seconds", 45)),
        max_tokens=int(raw.get("max_tokens", 90)),
        temperature=float(raw.get("temperature", 0.8)),
        repetition_penalty=float(raw.get("repetition_penalty", 1.1)),
        stream=bool(raw.get("stream", False)),
        hardware_target=str(raw.get("hardware_target", "auto")),
    )


def llm_client_from_config(config: Any, logger: Optional[object] = None) -> LLMClient:
    return LLMClient(settings=llm_settings_from_config(config), logger=logger)


# ---------------------------------------------------------------------------
# Optional smoke test
# ---------------------------------------------------------------------------


if __name__ == "__main__":
    print("LLMClient smoke test requires a running OpenAI-compatible LLM service.")
    print("Use llm_client_from_config(config) from the reply engine or main orchestrator.")
