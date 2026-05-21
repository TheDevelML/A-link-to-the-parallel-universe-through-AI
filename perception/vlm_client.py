"""
AI Commentator v3.0
perception/vlm_client.py

Purpose:
    Call the configured vision-language model service and return structured
    VisualStateResult objects.

Why this exists:
    The rest of the pipeline should not know how Ollama/OpenAI-compatible vision
    requests are formatted. This client owns the HTTP request, timeout handling,
    response extraction, prompt construction, parsing, and latency logging.

Design principle:
    The VLM is a structured visual sensor, not a storyteller.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional
import time

import requests

from diagnostics.logger import LatencyTimer
from perception.visual_schema import (
    VisualStateResult,
    build_visual_prompt,
    parse_visual_response,
)


class VLMClientError(Exception):
    """Raised when the VLM client cannot complete a request."""


@dataclass(frozen=True)
class VLMClientSettings:
    """Settings for the VLM HTTP client."""

    enabled: bool = True
    provider: str = "ollama_openai_compatible"
    url: str = "http://localhost:11434/v1/chat/completions"
    model: str = "qwen2.5vl:7b"
    timeout_seconds: float = 60.0
    max_tokens: int = 420
    temperature: float = 0.1
    structured_output_required: bool = True
    hardware_target: str = "auto"


@dataclass(frozen=True)
class VLMRequest:
    """A single structured visual analysis request."""

    image_b64: str
    prompt: str
    profile_field_names: List[str]
    context: Dict[str, Any]
    request_reason: str = "unspecified"
    frame_id: str = ""


@dataclass(frozen=True)
class VLMResponse:
    """Structured response from a VLM request."""

    result: VisualStateResult
    raw_text: str
    duration_seconds: float
    model: str
    provider: str
    request_reason: str
    frame_id: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "result": self.result.to_dict(),
            "raw_text": self.raw_text,
            "duration_seconds": self.duration_seconds,
            "model": self.model,
            "provider": self.provider,
            "request_reason": self.request_reason,
            "frame_id": self.frame_id,
        }


class VLMClient:
    """
    HTTP client for OpenAI-compatible VLM services.

    Current target: Ollama's OpenAI-compatible chat completions endpoint.
    The class is intentionally small so another provider can be added later.
    """

    def __init__(self, settings: VLMClientSettings, logger: Optional[object] = None) -> None:
        self.settings = settings
        self.logger = logger
        self.requests_started = 0
        self.requests_succeeded = 0
        self.requests_failed = 0
        self.last_error = ""

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def analyze_frame(
        self,
        image_b64: str,
        profile_spec: Optional[Any] = None,
        context: Optional[Dict[str, Any]] = None,
        request_reason: str = "unspecified",
        frame_id: str = "",
    ) -> VLMResponse:
        """
        Analyze one frame and return a structured VLMResponse.

        profile_spec may provide extra schema fields and visual instructions.
        """

        if not self.settings.enabled:
            raise VLMClientError("VLM service is disabled by config.")

        context = context or {}
        prompt = build_visual_prompt(profile_spec=profile_spec, context=context)
        profile_field_names = _profile_field_names(profile_spec)

        request = VLMRequest(
            image_b64=image_b64,
            prompt=prompt,
            profile_field_names=profile_field_names,
            context=context,
            request_reason=request_reason,
            frame_id=frame_id,
        )

        return self._send_request(request)

    def check_health(self) -> bool:
        """
        Best-effort service health check.

        For OpenAI-compatible chat endpoints, the exact chat URL usually does not
        support GET cleanly. We therefore check the base service URL when possible.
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

    def _send_request(self, request: VLMRequest) -> VLMResponse:
        timer = LatencyTimer("vlm_request")
        self.requests_started += 1

        self._log_info(
            "VLM",
            "VLM request started",
            model=self.settings.model,
            provider=self.settings.provider,
            reason=request.request_reason,
            frame_id=request.frame_id,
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

            raw_text = extract_chat_completion_text(response.json())
            timer.mark("text_extracted")

            result = parse_visual_response(
                raw_text,
                profile_field_names=request.profile_field_names,
            )
            timer.mark("parsed")

            duration = timer.elapsed_ms() / 1000.0
            self.requests_succeeded += 1

            vlm_response = VLMResponse(
                result=result,
                raw_text=raw_text,
                duration_seconds=duration,
                model=self.settings.model,
                provider=self.settings.provider,
                request_reason=request.request_reason,
                frame_id=request.frame_id,
            )

            self._log_info(
                "VLM",
                "VLM request finished",
                duration_seconds=round(duration, 3),
                screen_mode=result.screen_mode,
                event=result.notable_event,
                confidence=result.confidence,
                caption=result.short_caption,
                visible_text_count=len(result.visible_text),
                profile_field_keys=list(result.profile_fields.keys())[:12],
            )
            self._log_latency("vlm_request", timer, response=vlm_response.to_dict())
            return vlm_response

        except Exception as error:  # noqa: BLE001
            timer.mark("failed")
            self.requests_failed += 1
            self.last_error = str(error)
            self._log_exception(
                "VLM",
                "VLM request failed",
                error,
                reason=request.request_reason,
                frame_id=request.frame_id,
                model=self.settings.model,
                url=self.settings.url,
            )
            self._log_latency("vlm_request_failed", timer, error=str(error))
            raise VLMClientError(str(error)) from error

    def _build_payload(self, request: VLMRequest) -> Dict[str, Any]:
        return {
            "model": self.settings.model,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": "data:image/jpeg;base64," + request.image_b64,
                            },
                        },
                        {
                            "type": "text",
                            "text": request.prompt,
                        },
                    ],
                }
            ],
            "max_tokens": self.settings.max_tokens,
            "temperature": self.settings.temperature,
            "stream": False,
        }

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
            self.logger.service_check("vlm", ok=ok, **fields)


# ---------------------------------------------------------------------------
# Response extraction helpers
# ---------------------------------------------------------------------------


def extract_chat_completion_text(data: Dict[str, Any]) -> str:
    """Extract assistant text from an OpenAI-compatible chat completion response."""

    choices = data.get("choices")
    if not isinstance(choices, list) or not choices:
        raise VLMClientError("VLM response missing choices.")

    first = choices[0]
    if not isinstance(first, dict):
        raise VLMClientError("VLM response choice is not an object.")

    message = first.get("message")
    if isinstance(message, dict):
        content = message.get("content")
        if isinstance(content, str):
            return content.strip()

        # Some providers may return structured content blocks.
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

    raise VLMClientError("Could not extract text from VLM response.")


def _profile_field_names(profile_spec: Optional[Any]) -> List[str]:
    if profile_spec is None:
        return []
    extra = getattr(profile_spec, "extra_schema_fields", {}) or {}
    if isinstance(extra, dict):
        return [str(key) for key in extra.keys()]
    return []


# ---------------------------------------------------------------------------
# Construction from config
# ---------------------------------------------------------------------------


def vlm_settings_from_config(config: Any) -> VLMClientSettings:
    service = config.service("vlm") if hasattr(config, "service") else None
    raw = service.raw if service is not None else {}

    return VLMClientSettings(
        enabled=bool(raw.get("enabled", True)),
        provider=str(raw.get("provider", "ollama_openai_compatible")),
        url=str(raw.get("url", "http://localhost:11434/v1/chat/completions")),
        model=str(raw.get("model", "qwen2.5vl:7b")),
        timeout_seconds=float(raw.get("timeout_seconds", 60)),
        max_tokens=int(raw.get("max_tokens", 180)),
        temperature=float(raw.get("temperature", 0.1)),
        structured_output_required=bool(raw.get("structured_output_required", True)),
        hardware_target=str(raw.get("hardware_target", "auto")),
    )


def vlm_client_from_config(config: Any, logger: Optional[object] = None) -> VLMClient:
    return VLMClient(settings=vlm_settings_from_config(config), logger=logger)


# ---------------------------------------------------------------------------
# Optional smoke test
# ---------------------------------------------------------------------------


if __name__ == "__main__":
    print("VLMClient smoke test requires a real base64 image and running VLM service.")
    print("Use vlm_client_from_config(config) from the perception manager or main orchestrator.")
