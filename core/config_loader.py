"""
AI Commentator v3.0
core/config_loader.py

Purpose:
    Load, validate, and normalize the universal pipeline configuration.

Why this exists:
    v3.0 is designed as a universal AI companion engine. The rest of the
    pipeline should not hard-code paths, model names, character names, ports,
    GPU assumptions, TTS modes, or game profiles. This loader is the single
    entry point for reading config/default.yaml and turning it into a stable
    runtime object.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, Optional
import json
import os


class ConfigError(Exception):
    """Raised when the configuration file is missing, invalid, or incomplete."""


@dataclass(frozen=True)
class ServiceConfig:
    """Normalized service information for model/server style backends."""

    name: str
    enabled: bool
    provider: str
    url: Optional[str]
    model: Optional[str]
    timeout_seconds: float
    hardware_target: str
    raw: Dict[str, Any]


@dataclass(frozen=True)
class RuntimeConfig:
    """Top-level normalized config object used by the pipeline."""

    config_path: Path
    project_root: Path
    logs_dir: Path
    metrics_dir: Path
    screenshots_dir: Path
    characters_dir: Path
    vosk_model_path: Path
    active_profile: str
    fallback_profile: str
    active_character: str
    mode: str
    services: Dict[str, ServiceConfig]
    raw: Dict[str, Any]

    def service(self, name: str) -> ServiceConfig:
        """Return a normalized service config by name, or raise a clear error."""
        try:
            return self.services[name]
        except KeyError as exc:
            available = ", ".join(sorted(self.services)) or "none"
            raise ConfigError(f"Service '{name}' is not configured. Available: {available}") from exc

    def section(self, name: str) -> Dict[str, Any]:
        """Return a raw top-level section as a dictionary."""
        value = self.raw.get(name, {})
        if not isinstance(value, dict):
            raise ConfigError(f"Config section '{name}' must be a mapping/object.")
        return value


# ---------------------------------------------------------------------------
# Public loader
# ---------------------------------------------------------------------------


def load_config(config_path: str | os.PathLike[str] = "config/default.yaml") -> RuntimeConfig:
    """
    Load the pipeline configuration and return a normalized RuntimeConfig.

    Supports YAML when PyYAML is installed. JSON is also supported so the project
    can still run in minimal environments if a .json config is used later.
    """

    path = Path(config_path).expanduser().resolve()
    if not path.exists():
        raise ConfigError(f"Config file not found: {path}")

    raw = _read_config_file(path)
    if not isinstance(raw, dict):
        raise ConfigError("Top-level config must be a mapping/object.")

    _validate_required_sections(raw, required=("runtime", "paths", "services"))

    runtime = _expect_mapping(raw, "runtime")
    paths = _expect_mapping(raw, "paths")
    services_raw = _expect_mapping(raw, "services")

    project_root = _normalize_path(paths.get("project_root", "."), base=path.parent.parent)

    normalized = RuntimeConfig(
        config_path=path,
        project_root=project_root,
        logs_dir=_normalize_path(paths.get("logs_dir", "logs"), base=project_root),
        metrics_dir=_normalize_path(paths.get("metrics_dir", "metrics"), base=project_root),
        screenshots_dir=_normalize_path(paths.get("screenshots_dir", "debug_screenshots"), base=project_root),
        characters_dir=_normalize_path(paths.get("characters_dir", "characters"), base=project_root),
        vosk_model_path=_normalize_path(paths.get("vosk_model_path", "models/vosk"), base=project_root),
        active_profile=str(runtime.get("active_profile", "generic")),
        fallback_profile=str(runtime.get("fallback_profile", "generic")),
        active_character=str(runtime.get("active_character", "")),
        mode=str(runtime.get("mode", "live")),
        services=_normalize_services(services_raw),
        raw=raw,
    )

    _validate_runtime_config(normalized)
    return normalized


# ---------------------------------------------------------------------------
# File parsing
# ---------------------------------------------------------------------------


def _read_config_file(path: Path) -> Dict[str, Any]:
    suffix = path.suffix.lower()

    if suffix in (".yaml", ".yml"):
        try:
            import yaml  # type: ignore
        except ImportError as exc:
            raise ConfigError(
                "YAML config requires PyYAML. Install it with: pip install pyyaml\n"
                "Alternatively, use a JSON config file."
            ) from exc

        with path.open("r", encoding="utf-8") as file:
            data = yaml.safe_load(file)
        return data or {}

    if suffix == ".json":
        with path.open("r", encoding="utf-8") as file:
            return json.load(file)

    raise ConfigError(f"Unsupported config file type '{path.suffix}'. Use .yaml, .yml, or .json.")


# ---------------------------------------------------------------------------
# Normalization
# ---------------------------------------------------------------------------


def _normalize_services(services_raw: Dict[str, Any]) -> Dict[str, ServiceConfig]:
    services: Dict[str, ServiceConfig] = {}

    for name, value in services_raw.items():
        if not isinstance(value, dict):
            continue

        # The TTS section contains nested modes instead of a single model URL.
        # We still normalize the top-level section so the rest of the pipeline
        # can query whether TTS is enabled, then read raw mode details as needed.
        services[name] = ServiceConfig(
            name=name,
            enabled=bool(value.get("enabled", False)),
            provider=str(value.get("provider", value.get("default_mode", ""))),
            url=_optional_str(value.get("url")),
            model=_optional_str(value.get("model")),
            timeout_seconds=float(value.get("timeout_seconds", 30)),
            hardware_target=str(value.get("hardware_target", "auto")),
            raw=value,
        )

    return services


def _normalize_path(value: Any, base: Path) -> Path:
    if value is None:
        return base

    raw_path = Path(str(value).replace("\\", "/")).expanduser()
    if raw_path.is_absolute():
        return raw_path
    return (base / raw_path).resolve()


def _optional_str(value: Any) -> Optional[str]:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


# ---------------------------------------------------------------------------
# Validation helpers
# ---------------------------------------------------------------------------


def _validate_required_sections(raw: Dict[str, Any], required: Iterable[str]) -> None:
    missing = [name for name in required if name not in raw]
    if missing:
        raise ConfigError("Missing required config section(s): " + ", ".join(missing))



def _expect_mapping(raw: Dict[str, Any], key: str) -> Dict[str, Any]:
    value = raw.get(key)
    if not isinstance(value, dict):
        raise ConfigError(f"Config section '{key}' must be a mapping/object.")
    return value



def _validate_runtime_config(config: RuntimeConfig) -> None:
    if not config.active_profile:
        raise ConfigError("runtime.active_profile cannot be empty.")

    if not config.fallback_profile:
        raise ConfigError("runtime.fallback_profile cannot be empty.")

    if not config.active_character:
        raise ConfigError("runtime.active_character cannot be empty.")

    for required_service in ("vlm", "llm", "tts"):
        if required_service not in config.services:
            raise ConfigError(f"services.{required_service} is required.")

    # These directories do not have to exist before startup, but the paths must
    # be resolved so the diagnostics layer can create them later.
    _assert_reasonable_path(config.project_root, "paths.project_root")
    _assert_reasonable_path(config.logs_dir, "paths.logs_dir")
    _assert_reasonable_path(config.metrics_dir, "paths.metrics_dir")
    _assert_reasonable_path(config.screenshots_dir, "paths.screenshots_dir")

    # External resources may not exist on every dev machine, so do not hard-fail
    # on characters_dir or vosk_model_path here. Service checks can warn later.



def _assert_reasonable_path(path: Path, label: str) -> None:
    if not str(path):
        raise ConfigError(f"{label} resolved to an empty path.")


# ---------------------------------------------------------------------------
# Optional command-line smoke test
# ---------------------------------------------------------------------------


def describe_config(config: RuntimeConfig) -> str:
    """Return a short human-readable summary for startup logs/debugging."""

    enabled_services = [name for name, svc in sorted(config.services.items()) if svc.enabled]
    disabled_services = [name for name, svc in sorted(config.services.items()) if not svc.enabled]

    lines = [
        "AI Commentator v3.0 config loaded",
        f"  config:       {config.config_path}",
        f"  project_root: {config.project_root}",
        f"  mode:         {config.mode}",
        f"  profile:      {config.active_profile} (fallback: {config.fallback_profile})",
        f"  character:    {config.active_character}",
        f"  enabled:      {', '.join(enabled_services) if enabled_services else 'none'}",
        f"  disabled:     {', '.join(disabled_services) if disabled_services else 'none'}",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    try:
        cfg = load_config()
        print(describe_config(cfg))
    except ConfigError as error:
        print(f"[CONFIG ERROR] {error}")
        raise SystemExit(1)
