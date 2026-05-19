"""
AI Commentator v3.0
services/health_check.py

Purpose:
    Run startup diagnostics before the live pipeline begins.

Why this exists:
    v3.0 depends on several moving parts: config files, profile files, character
    cards, Vosk model files, screen capture, microphone devices, VLM service,
    LLM service, and optional AllTalk quality TTS. A clean startup checker makes
    failures obvious before the pipeline starts silently misbehaving.

Design principle:
    Health checks should report clearly. They should not pretend optional systems
    are required. A missing AllTalk service can be a warning if fast Windows TTS
    is available; a missing config or active character card is a startup blocker.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional
import importlib.util
import platform


@dataclass(frozen=True)
class HealthCheckResult:
    """Single diagnostic result."""

    name: str
    ok: bool
    severity: str = "required"  # required, warning, optional
    message: str = ""
    details: Dict[str, Any] = field(default_factory=dict)

    @property
    def blocks_startup(self) -> bool:
        return self.severity == "required" and not self.ok

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "ok": self.ok,
            "severity": self.severity,
            "message": self.message,
            "details": self.details,
            "blocks_startup": self.blocks_startup,
        }


@dataclass(frozen=True)
class HealthReport:
    """Full startup health report."""

    results: List[HealthCheckResult]

    @property
    def ok_to_start(self) -> bool:
        return not any(result.blocks_startup for result in self.results)

    @property
    def required_failures(self) -> List[HealthCheckResult]:
        return [result for result in self.results if result.blocks_startup]

    @property
    def warnings(self) -> List[HealthCheckResult]:
        return [result for result in self.results if not result.ok and result.severity in ("warning", "optional")]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "ok_to_start": self.ok_to_start,
            "required_failures": [result.to_dict() for result in self.required_failures],
            "warnings": [result.to_dict() for result in self.warnings],
            "results": [result.to_dict() for result in self.results],
        }

    def human_summary(self) -> str:
        lines = []
        status = "PASS" if self.ok_to_start else "BLOCKED"
        lines.append(f"Startup health check: {status}")

        for result in self.results:
            marker = "OK" if result.ok else "FAIL"
            lines.append(f"[{marker}] {result.name} ({result.severity}) - {result.message}")
            if result.details:
                compact = ", ".join(f"{key}={value}" for key, value in result.details.items())
                lines.append(f"      {compact}")

        return "\n".join(lines)


class HealthChecker:
    """Runs startup diagnostics for configured pipeline dependencies."""

    def __init__(self, config: Any, logger: Optional[object] = None) -> None:
        self.config = config
        self.logger = logger

    def run_all(
        self,
        vlm_client: Optional[Any] = None,
        llm_client: Optional[Any] = None,
        alltalk_engine: Optional[Any] = None,
        character_manager: Optional[Any] = None,
        profile_manager: Optional[Any] = None,
    ) -> HealthReport:
        results: List[HealthCheckResult] = []

        results.append(self.check_python_version())
        results.extend(self.check_required_python_packages())
        results.append(self.check_project_paths())
        results.append(self.check_vosk_model())
        results.append(self.check_character_folder())
        results.append(self.check_active_character(character_manager))
        results.append(self.check_profiles(profile_manager))
        results.append(self.check_audio_input_devices())
        results.append(self.check_screen_capture_imports())

        if vlm_client is not None:
            results.append(self.check_vlm_service(vlm_client))
        else:
            results.append(HealthCheckResult("vlm_service", False, "warning", "VLM client was not provided for health check."))

        if llm_client is not None:
            results.append(self.check_llm_service(llm_client))
        else:
            results.append(HealthCheckResult("llm_service", False, "warning", "LLM client was not provided for health check."))

        if alltalk_engine is not None:
            results.append(self.check_alltalk_service(alltalk_engine))
        else:
            results.append(HealthCheckResult("alltalk_service", False, "optional", "AllTalk engine was not provided; quality TTS may be unavailable."))

        report = HealthReport(results=results)
        self._log_report(report)
        return report

    # ------------------------------------------------------------------
    # Individual checks
    # ------------------------------------------------------------------

    def check_python_version(self) -> HealthCheckResult:
        version = platform.python_version()
        ok = tuple(int(part) for part in version.split(".")[:2]) >= (3, 10)
        return HealthCheckResult(
            name="python_version",
            ok=ok,
            severity="required",
            message=f"Python {version}" if ok else f"Python {version}; Python 3.10+ recommended/required.",
            details={"version": version},
        )

    def check_required_python_packages(self) -> List[HealthCheckResult]:
        required = [
            "yaml",
            "requests",
            "numpy",
            "cv2",
            "mss",
            "sounddevice",
            "vosk",
            "scipy",
            "soundfile",
        ]

        results: List[HealthCheckResult] = []
        for package in required:
            ok = importlib.util.find_spec(package) is not None
            results.append(
                HealthCheckResult(
                    name=f"python_package:{package}",
                    ok=ok,
                    severity="required" if package not in ("soundfile",) else "warning",
                    message="Package available." if ok else "Package missing.",
                )
            )
        return results

    def check_project_paths(self) -> HealthCheckResult:
        project_root = Path(getattr(self.config, "project_root", "."))
        logs_dir = Path(getattr(self.config, "logs_dir", project_root / "logs"))
        metrics_dir = Path(getattr(self.config, "metrics_dir", project_root / "metrics"))

        try:
            logs_dir.mkdir(parents=True, exist_ok=True)
            metrics_dir.mkdir(parents=True, exist_ok=True)
            ok = project_root.exists()
        except Exception as error:  # noqa: BLE001
            return HealthCheckResult(
                name="project_paths",
                ok=False,
                severity="required",
                message=f"Could not create/access project paths: {error}",
                details={"project_root": str(project_root), "logs_dir": str(logs_dir), "metrics_dir": str(metrics_dir)},
            )

        return HealthCheckResult(
            name="project_paths",
            ok=ok,
            severity="required",
            message="Project paths are accessible." if ok else "Project root does not exist.",
            details={"project_root": str(project_root), "logs_dir": str(logs_dir), "metrics_dir": str(metrics_dir)},
        )

    def check_vosk_model(self) -> HealthCheckResult:
        path = Path(getattr(self.config, "vosk_model_path", "models/vosk"))
        ok = path.exists() and path.is_dir()
        return HealthCheckResult(
            name="vosk_model",
            ok=ok,
            severity="required",
            message="Vosk model folder found." if ok else "Vosk model folder missing.",
            details={"path": str(path)},
        )

    def check_character_folder(self) -> HealthCheckResult:
        path = Path(getattr(self.config, "characters_dir", "characters"))
        exists = path.exists() and path.is_dir()
        count = 0
        if exists:
            count = len(list(path.glob("*.png"))) + len(list(path.glob("*.json")))
        ok = exists and count > 0
        return HealthCheckResult(
            name="character_folder",
            ok=ok,
            severity="required",
            message="Character cards found." if ok else "No character cards found or folder missing.",
            details={"path": str(path), "card_count": count},
        )

    def check_active_character(self, character_manager: Optional[Any]) -> HealthCheckResult:
        if character_manager is None:
            return HealthCheckResult("active_character", False, "warning", "Character manager not provided for health check.")

        try:
            context = character_manager.character_context()
            ok = bool(context.get("name")) and bool(context.get("prompt_length_chars", 0))
            return HealthCheckResult(
                name="active_character",
                ok=ok,
                severity="required",
                message=f"Active character loaded: {context.get('name')}" if ok else "Active character is not fully loaded.",
                details=context,
            )
        except Exception as error:  # noqa: BLE001
            return HealthCheckResult("active_character", False, "required", f"Active character check failed: {error}")

    def check_profiles(self, profile_manager: Optional[Any]) -> HealthCheckResult:
        if profile_manager is None:
            return HealthCheckResult("profiles", False, "warning", "Profile manager not provided for health check.")

        try:
            names = profile_manager.names()
            active = profile_manager.active_profile().name
            ok = "generic" in names and bool(active)
            return HealthCheckResult(
                name="profiles",
                ok=ok,
                severity="required",
                message=f"Profiles loaded. Active: {active}" if ok else "Generic profile or active profile missing.",
                details={"profiles": names, "active": active},
            )
        except Exception as error:  # noqa: BLE001
            return HealthCheckResult("profiles", False, "required", f"Profile check failed: {error}")

    def check_audio_input_devices(self) -> HealthCheckResult:
        try:
            import sounddevice as sd

            devices = sd.query_devices()
            input_devices = [
                {"index": index, "name": device.get("name"), "channels": device.get("max_input_channels")}
                for index, device in enumerate(devices)
                if int(device.get("max_input_channels", 0)) > 0
            ]
            ok = len(input_devices) > 0
            return HealthCheckResult(
                name="audio_input_devices",
                ok=ok,
                severity="required",
                message="Audio input devices found." if ok else "No microphone/input devices found.",
                details={"input_device_count": len(input_devices), "devices": input_devices[:10]},
            )
        except Exception as error:  # noqa: BLE001
            return HealthCheckResult("audio_input_devices", False, "required", f"Audio device check failed: {error}")

    def check_screen_capture_imports(self) -> HealthCheckResult:
        try:
            from mss import mss

            with mss() as capture:
                monitors = capture.monitors
            ok = len(monitors) > 0
            return HealthCheckResult(
                name="screen_capture",
                ok=ok,
                severity="required",
                message="Screen capture backend available." if ok else "No monitors detected by mss.",
                details={"monitor_count": max(0, len(monitors) - 1)},
            )
        except Exception as error:  # noqa: BLE001
            return HealthCheckResult("screen_capture", False, "required", f"Screen capture check failed: {error}")

    def check_vlm_service(self, vlm_client: Any) -> HealthCheckResult:
        try:
            ok = bool(vlm_client.check_health())
            return HealthCheckResult(
                name="vlm_service",
                ok=ok,
                severity="warning",
                message="VLM service reachable." if ok else "VLM service not reachable; visual refresh will fail.",
                details=vlm_client.stats() if hasattr(vlm_client, "stats") else {},
            )
        except Exception as error:  # noqa: BLE001
            return HealthCheckResult("vlm_service", False, "warning", f"VLM health check failed: {error}")

    def check_llm_service(self, llm_client: Any) -> HealthCheckResult:
        try:
            ok = bool(llm_client.check_health())
            return HealthCheckResult(
                name="llm_service",
                ok=ok,
                severity="warning",
                message="LLM service reachable." if ok else "LLM service not reachable; replies will fail.",
                details=llm_client.stats() if hasattr(llm_client, "stats") else {},
            )
        except Exception as error:  # noqa: BLE001
            return HealthCheckResult("llm_service", False, "warning", f"LLM health check failed: {error}")

    def check_alltalk_service(self, alltalk_engine: Any) -> HealthCheckResult:
        try:
            if not hasattr(alltalk_engine, "check_health"):
                return HealthCheckResult("alltalk_service", False, "optional", "AllTalk engine does not expose health check.")
            ok = bool(alltalk_engine.check_health())
            return HealthCheckResult(
                name="alltalk_service",
                ok=ok,
                severity="optional",
                message="AllTalk service reachable." if ok else "AllTalk service not reachable; quality TTS will fall back to fast mode.",
                details=alltalk_engine.stats() if hasattr(alltalk_engine, "stats") else {},
            )
        except Exception as error:  # noqa: BLE001
            return HealthCheckResult("alltalk_service", False, "optional", f"AllTalk health check failed: {error}")

    # ------------------------------------------------------------------
    # Logging
    # ------------------------------------------------------------------

    def _log_report(self, report: HealthReport) -> None:
        if self.logger is None:
            return

        if hasattr(self.logger, "info"):
            self.logger.info(
                "HEALTH",
                "Startup health check complete",
                ok_to_start=report.ok_to_start,
                required_failures=len(report.required_failures),
                warnings=len(report.warnings),
            )

        if hasattr(self.logger, "metric"):
            self.logger.metric("startup_health_check", **report.to_dict())


# ---------------------------------------------------------------------------
# Construction helper
# ---------------------------------------------------------------------------


def health_checker_from_config(config: Any, logger: Optional[object] = None) -> HealthChecker:
    return HealthChecker(config=config, logger=logger)


# ---------------------------------------------------------------------------
# Optional smoke test
# ---------------------------------------------------------------------------


if __name__ == "__main__":
    print("HealthChecker smoke test is usually run from main.py after config and managers are created.")
