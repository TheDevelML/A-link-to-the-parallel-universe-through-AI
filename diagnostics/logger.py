"""
AI Commentator v3.0
 diagnostics/logger.py

Purpose:
    Provide one logging and metrics interface for the entire pipeline.

Why this exists:
    The old prototype had useful timestamped console logs, but v3.0 needs both
    human-readable logs and structured metrics. Human logs help during live
    debugging. JSONL metrics make it possible to analyze latency, dropped replies,
    VLM usage, TTS behavior, profile decisions, and service health later.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional
import json
import sys
import threading
import time
import traceback


@dataclass(frozen=True)
class LogSettings:
    """Runtime logging settings pulled from config/default.yaml."""

    level: str = "info"
    human_log_enabled: bool = True
    metrics_jsonl_enabled: bool = True
    log_latency_breakdown: bool = True
    log_dropped_replies: bool = True
    log_vlm_cache_decisions: bool = True
    log_profile_decisions: bool = True
    log_gpu_notes: bool = True


@dataclass
class LatencyTimer:
    """Small helper for measuring pipeline stage durations."""

    name: str
    start_time: float = field(default_factory=time.perf_counter)
    marks: Dict[str, float] = field(default_factory=dict)

    def mark(self, label: str) -> None:
        self.marks[label] = time.perf_counter()

    def elapsed_ms(self) -> float:
        return (time.perf_counter() - self.start_time) * 1000.0

    def duration_between_ms(self, start_label: str, end_label: str) -> Optional[float]:
        if start_label not in self.marks or end_label not in self.marks:
            return None
        return (self.marks[end_label] - self.marks[start_label]) * 1000.0

    def summary(self) -> Dict[str, Any]:
        previous_label = "start"
        previous_time = self.start_time
        stages: Dict[str, float] = {}

        for label, marked_time in self.marks.items():
            stages[f"{previous_label}_to_{label}_ms"] = round((marked_time - previous_time) * 1000.0, 2)
            previous_label = label
            previous_time = marked_time

        stages[f"{previous_label}_to_now_ms"] = round((time.perf_counter() - previous_time) * 1000.0, 2)

        return {
            "name": self.name,
            "total_ms": round(self.elapsed_ms(), 2),
            "stages": stages,
        }


class PipelineLogger:
    """
    Thread-safe logger for human-readable logs and JSONL metrics.

    Use this everywhere instead of print(). This keeps timing, formatting,
    file output, and future metrics analysis consistent across modules.
    """

    LEVELS = {
        "debug": 10,
        "info": 20,
        "warning": 30,
        "error": 40,
        "critical": 50,
    }

    def __init__(
        self,
        logs_dir: Path,
        metrics_dir: Path,
        settings: Optional[LogSettings] = None,
        session_name: Optional[str] = None,
    ) -> None:
        self.settings = settings or LogSettings()
        self.logs_dir = Path(logs_dir)
        self.metrics_dir = Path(metrics_dir)
        self.session_name = session_name or datetime.now().strftime("session_%Y%m%d_%H%M%S")
        self._start_time = time.perf_counter()
        self._lock = threading.RLock()
        self._closed = False

        self.logs_dir.mkdir(parents=True, exist_ok=True)
        self.metrics_dir.mkdir(parents=True, exist_ok=True)

        self.human_log_path = self.logs_dir / f"{self.session_name}.log"
        self.metrics_path = self.metrics_dir / f"{self.session_name}.jsonl"

        self._human_file = None
        self._metrics_file = None

        if self.settings.human_log_enabled:
            self._human_file = self.human_log_path.open("a", encoding="utf-8", buffering=1)

        if self.settings.metrics_jsonl_enabled:
            self._metrics_file = self.metrics_path.open("a", encoding="utf-8", buffering=1)

        self.info(
            "LOGGER",
            "Pipeline logger initialized",
            human_log=str(self.human_log_path),
            metrics_log=str(self.metrics_path),
            configured_level=self.settings.level,
        )

    # ------------------------------------------------------------------
    # Main log API
    # ------------------------------------------------------------------

    def debug(self, component: str, message: str, **fields: Any) -> None:
        self.log("debug", component, message, **fields)

    def info(self, component: str, message: str, **fields: Any) -> None:
        self.log("info", component, message, **fields)

    def warning(self, component: str, message: str, **fields: Any) -> None:
        self.log("warning", component, message, **fields)

    def error(self, component: str, message: str, **fields: Any) -> None:
        self.log("error", component, message, **fields)

    def critical(self, component: str, message: str, **fields: Any) -> None:
        self.log("critical", component, message, **fields)

    def exception(self, component: str, message: str, error: BaseException, **fields: Any) -> None:
        fields = dict(fields)
        fields.update(
            {
                "error_type": type(error).__name__,
                "error_message": str(error),
                "traceback": traceback.format_exc(),
            }
        )
        self.log("error", component, message, **fields)

    def metric(self, event_name: str, **fields: Any) -> None:
        """Write a structured metrics-only event, while optionally echoing in debug logs."""
        record = self._base_record("metric", "METRIC", event_name, fields)

        with self._lock:
            if self._metrics_file is not None:
                self._metrics_file.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")

        if self._should_log("debug"):
            self.debug("METRIC", event_name, **fields)

    def latency(self, event_name: str, timer: LatencyTimer, **fields: Any) -> None:
        """Record a structured latency summary."""
        payload = dict(fields)
        payload.update(timer.summary())
        self.metric(event_name, **payload)

        if self.settings.log_latency_breakdown:
            self.info("LATENCY", event_name, **payload)

    # ------------------------------------------------------------------
    # Specialized pipeline helpers
    # ------------------------------------------------------------------

    def service_check(self, service: str, ok: bool, **fields: Any) -> None:
        level = "info" if ok else "warning"
        message = "Service check passed" if ok else "Service check failed"
        self.log(level, "SERVICE", message, service=service, ok=ok, **fields)
        self.metric("service_check", service=service, ok=ok, **fields)

    def dropped_reply(self, reason: str, **fields: Any) -> None:
        if self.settings.log_dropped_replies:
            self.info("RESPONSE", "Reply dropped", reason=reason, **fields)
        self.metric("reply_dropped", reason=reason, **fields)

    def vlm_cache_decision(self, decision: str, **fields: Any) -> None:
        if self.settings.log_vlm_cache_decisions:
            self.debug("PERCEPTION", "VLM cache decision", decision=decision, **fields)
        self.metric("vlm_cache_decision", decision=decision, **fields)

    def profile_decision(self, profile: str, confidence: Optional[float] = None, **fields: Any) -> None:
        if self.settings.log_profile_decisions:
            self.info("PROFILE", "Profile decision", profile=profile, confidence=confidence, **fields)
        self.metric("profile_decision", profile=profile, confidence=confidence, **fields)

    def gpu_note(self, message: str, **fields: Any) -> None:
        if self.settings.log_gpu_notes:
            self.info("GPU", message, **fields)
        self.metric("gpu_note", message=message, **fields)

    # ------------------------------------------------------------------
    # Core implementation
    # ------------------------------------------------------------------

    def log(self, level: str, component: str, message: str, **fields: Any) -> None:
        level = level.lower().strip()
        if level not in self.LEVELS:
            level = "info"

        if not self._should_log(level):
            return

        record = self._base_record(level, component, message, fields)
        human_line = self._format_human_line(record)

        with self._lock:
            if self._closed:
                return

            print(human_line, flush=True)

            if self._human_file is not None:
                self._human_file.write(human_line + "\n")

            if self._metrics_file is not None and level in ("warning", "error", "critical"):
                self._metrics_file.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")

    def _base_record(self, level: str, component: str, message: str, fields: Dict[str, Any]) -> Dict[str, Any]:
        now = datetime.now(timezone.utc)
        return {
            "timestamp_utc": now.isoformat(),
            "elapsed_seconds": round(time.perf_counter() - self._start_time, 3),
            "level": level,
            "component": component,
            "message": message,
            "fields": _json_safe(fields),
        }

    def _format_human_line(self, record: Dict[str, Any]) -> str:
        elapsed = record["elapsed_seconds"]
        level = str(record["level"]).upper().ljust(7)
        component = str(record["component"]).ljust(12)[:12]
        message = str(record["message"])
        fields = record.get("fields") or {}

        if fields:
            field_text = " ".join(f"{key}={_short_value(value)}" for key, value in fields.items())
            return f"[{elapsed:8.2f}s] [{level}] [{component}] {message} | {field_text}"

        return f"[{elapsed:8.2f}s] [{level}] [{component}] {message}"

    def _should_log(self, level: str) -> bool:
        configured = self.LEVELS.get(self.settings.level.lower(), 20)
        incoming = self.LEVELS.get(level.lower(), 20)
        return incoming >= configured

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True

            if self._human_file is not None:
                self._human_file.close()
                self._human_file = None

            if self._metrics_file is not None:
                self._metrics_file.close()
                self._metrics_file = None

    def __enter__(self) -> "PipelineLogger":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if exc is not None:
            self.exception("LOGGER", "Unhandled exception before logger shutdown", exc)
        self.close()


# ---------------------------------------------------------------------------
# Construction from RuntimeConfig
# ---------------------------------------------------------------------------


def logger_from_config(config: Any) -> PipelineLogger:
    """
    Create a PipelineLogger from the RuntimeConfig produced by core/config_loader.py.

    The argument is typed as Any to avoid an import cycle. The object only needs
    logs_dir, metrics_dir, and raw attributes.
    """

    logging_section = {}
    if hasattr(config, "raw") and isinstance(config.raw, dict):
        logging_section = config.raw.get("logging", {}) or {}

    settings = LogSettings(
        level=str(logging_section.get("level", "info")),
        human_log_enabled=bool(logging_section.get("human_log_enabled", True)),
        metrics_jsonl_enabled=bool(logging_section.get("metrics_jsonl_enabled", True)),
        log_latency_breakdown=bool(logging_section.get("log_latency_breakdown", True)),
        log_dropped_replies=bool(logging_section.get("log_dropped_replies", True)),
        log_vlm_cache_decisions=bool(logging_section.get("log_vlm_cache_decisions", True)),
        log_profile_decisions=bool(logging_section.get("log_profile_decisions", True)),
        log_gpu_notes=bool(logging_section.get("log_gpu_notes", True)),
    )

    return PipelineLogger(
        logs_dir=Path(config.logs_dir),
        metrics_dir=Path(config.metrics_dir),
        settings=settings,
    )


# ---------------------------------------------------------------------------
# JSON safety helpers
# ---------------------------------------------------------------------------


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}

    if isinstance(value, (list, tuple, set)):
        return [_json_safe(item) for item in value]

    if isinstance(value, Path):
        return str(value)

    if isinstance(value, (str, int, float, bool)) or value is None:
        return value

    return str(value)


def _short_value(value: Any, max_len: int = 140) -> str:
    text = str(value).replace("\n", "\\n")
    if len(text) > max_len:
        return text[: max_len - 3] + "..."
    return text


# ---------------------------------------------------------------------------
# Optional smoke test
# ---------------------------------------------------------------------------


if __name__ == "__main__":
    # This local smoke test does not require the full config loader. It only
    # proves that the logger can create files and write human + metric entries.
    root = Path.cwd()
    logger = PipelineLogger(root / "logs", root / "metrics", LogSettings(level="debug"))
    timer = LatencyTimer("logger_smoke_test")
    time.sleep(0.02)
    timer.mark("example_stage")
    logger.info("TEST", "Logger smoke test message", example=True)
    logger.metric("logger_smoke_test_metric", value=123)
    logger.latency("logger_smoke_test_latency", timer)
    logger.close()
    print("Logger smoke test complete.")
