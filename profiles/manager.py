"""
AI Commentator v3.0
profiles/manager.py

Purpose:
    Load, store, select, and auto-detect active profiles.

Why this exists:
    The core pipeline is universal. It should ask ProfileManager which profile is
    active instead of hard-coding game logic. The manager keeps the generic
    fallback available, loads configured profiles, and can switch profiles when
    the screen/app context strongly suggests a better match.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from threading import RLock
from typing import Any, Dict, Iterable, List, Optional

from core.events import (
    EventType,
    PipelineEvent,
    Confidence,
    Priority,
)
from profiles.base import BaseProfile, Profile, ProfileDetectionResult, load_profile_config
from profiles.generic.generic_profile import GenericProfile, load_generic_profile


@dataclass(frozen=True)
class ProfileManagerSettings:
    """Settings controlling profile loading and auto-detection."""

    active_profile: str = "generic"
    fallback_profile: str = "generic"
    auto_detect_profile: bool = True
    profile_confidence_threshold: float = 0.65
    fallback_to_generic_when_uncertain: bool = True


class ProfileManager:
    """
    Central registry and selector for game/app profiles.

    Responsibilities:
        - Load configured profiles
        - Keep track of the active profile
        - Keep a fallback profile available
        - Run profile detection from runtime context
        - Publish profile change events when connected to an event bus
    """

    def __init__(
        self,
        profiles: Dict[str, Profile],
        settings: Optional[ProfileManagerSettings] = None,
        logger: Optional[object] = None,
        event_bus: Optional[object] = None,
    ) -> None:
        self._lock = RLock()
        self.profiles = dict(profiles)
        self.settings = settings or ProfileManagerSettings()
        self.logger = logger
        self.event_bus = event_bus

        if self.settings.fallback_profile not in self.profiles:
            raise ValueError(f"Fallback profile '{self.settings.fallback_profile}' is not loaded.")

        if self.settings.active_profile not in self.profiles:
            if self.settings.fallback_to_generic_when_uncertain:
                self.active_profile_name = self.settings.fallback_profile
            else:
                raise ValueError(f"Active profile '{self.settings.active_profile}' is not loaded.")
        else:
            self.active_profile_name = self.settings.active_profile

        self._last_detection_results: List[ProfileDetectionResult] = []

        self._log_info(
            "PROFILE",
            "Profile manager initialized",
            active_profile=self.active_profile_name,
            fallback_profile=self.settings.fallback_profile,
            loaded_profiles=sorted(self.profiles.keys()),
        )

    # ------------------------------------------------------------------
    # Basic access
    # ------------------------------------------------------------------

    def active_profile(self) -> Profile:
        with self._lock:
            return self.profiles[self.active_profile_name]

    def fallback_profile(self) -> Profile:
        return self.profiles[self.settings.fallback_profile]

    def get(self, name: str) -> Optional[Profile]:
        return self.profiles.get(name)

    def names(self) -> List[str]:
        return sorted(self.profiles.keys())

    def last_detection_results(self) -> List[ProfileDetectionResult]:
        with self._lock:
            return list(self._last_detection_results)

    # ------------------------------------------------------------------
    # Manual profile selection
    # ------------------------------------------------------------------

    def set_active_profile(self, name: str, reason: str = "manual") -> bool:
        """
        Set the active profile by name.

        Returns True if the profile changed, False if it was already active.
        """

        with self._lock:
            if name not in self.profiles:
                raise ValueError(f"Profile '{name}' is not loaded. Available: {', '.join(self.names())}")

            old = self.active_profile_name
            if old == name:
                return False

            self.active_profile_name = name

        self._log_profile_decision(name, confidence=1.0, reason=reason, previous_profile=old)
        self._publish_profile_changed(old_profile=old, new_profile=name, confidence=1.0, reason=reason)
        return True

    # ------------------------------------------------------------------
    # Auto detection
    # ------------------------------------------------------------------

    def detect_best_profile(self, context: Dict[str, Any]) -> ProfileDetectionResult:
        """
        Ask every loaded profile whether it matches the current context and return
        the best result.
        """

        results: List[ProfileDetectionResult] = []

        for name, profile in self.profiles.items():
            try:
                result = profile.detect(context)
            except Exception as error:  # noqa: BLE001 - profile detection should not kill pipeline
                self._log_exception(
                    "PROFILE",
                    "Profile detection failed",
                    error,
                    profile=name,
                )
                continue

            results.append(result)

        results.sort(key=lambda item: item.confidence, reverse=True)

        with self._lock:
            self._last_detection_results = results

        if results:
            return results[0]

        return ProfileDetectionResult(
            profile_name=self.settings.fallback_profile,
            confidence=0.0,
            reason="no profiles returned detection results",
        )

    def maybe_auto_switch(self, context: Dict[str, Any]) -> Optional[ProfileDetectionResult]:
        """
        Detect the best profile and switch if confidence is high enough.

        Returns the detection result when a decision was made, otherwise None.
        """

        if not self.settings.auto_detect_profile:
            return None

        best = self.detect_best_profile(context)

        self._publish_profile_detected(best)
        self._log_profile_decision(
            best.profile_name,
            confidence=best.confidence,
            reason=best.reason,
            evidence=best.evidence,
        )

        threshold = self.settings.profile_confidence_threshold

        if best.confidence >= threshold and best.profile_name in self.profiles:
            self.set_active_profile(best.profile_name, reason=f"auto_detect: {best.reason}")
            return best

        if self.settings.fallback_to_generic_when_uncertain:
            current_name = self.active_profile_name
            fallback_name = self.settings.fallback_profile
            if current_name != fallback_name:
                self.set_active_profile(fallback_name, reason="auto_detect_uncertain_fallback")
                return best

        return best

    # ------------------------------------------------------------------
    # Event bus integration
    # ------------------------------------------------------------------

    def subscribe_to_bus(self, bus: Any, runtime_state: Optional[Any] = None) -> None:
        """
        Subscribe profile manager to useful events.

        RuntimeState is optional. If provided, profile detection uses its compact
        prompt_context() snapshot whenever visual state updates.
        """

        self.event_bus = bus

        def on_visual_update(event: PipelineEvent) -> None:
            if runtime_state is not None and hasattr(runtime_state, "prompt_context"):
                context = runtime_state.prompt_context()
            else:
                context = dict(event.payload)
            self.maybe_auto_switch(context)

        bus.subscribe(
            "profile_manager_visual_detection",
            EventType.VISUAL_STATE_UPDATED,
            on_visual_update,
            include_stale=False,
        )

    # ------------------------------------------------------------------
    # Profile utility passthroughs
    # ------------------------------------------------------------------

    def correct_transcript(self, text: str) -> str:
        """Apply active profile transcript correction."""
        return self.active_profile().correct_transcript(text)

    def classify_intent(self, text: str, context: Dict[str, Any]) -> Any:
        """Ask active profile for an intent hint."""
        return self.active_profile().classify_intent(text, context)

    def visual_prompt_spec(self, context: Dict[str, Any]) -> Any:
        """Ask active profile for VLM prompt additions."""
        return self.active_profile().visual_prompt_spec(context)

    def map_visual_event(self, visual_state: Dict[str, Any]) -> Any:
        """Ask active profile to map visual data into a universal event."""
        return self.active_profile().map_visual_event(visual_state)

    def response_guidance(self, context: Dict[str, Any]) -> Any:
        """Ask active profile for response guidance."""
        return self.active_profile().response_guidance(context)

    def domain_context_block(self, context: Dict[str, Any]) -> str:
        """Ask active profile for compact LLM domain context."""
        return self.active_profile().domain_context_block(context)

    # ------------------------------------------------------------------
    # Logging and event helpers
    # ------------------------------------------------------------------

    def _publish_profile_detected(self, result: ProfileDetectionResult) -> None:
        if self.event_bus is None or not hasattr(self.event_bus, "publish"):
            return

        self.event_bus.publish(
            PipelineEvent(
                event_type=EventType.PROFILE_DETECTED,
                source="profile_manager",
                payload={
                    "profile": result.profile_name,
                    "confidence": result.confidence,
                    "reason": result.reason,
                    "evidence": result.evidence,
                },
                priority=Priority.NORMAL,
                confidence=_confidence_from_float(result.confidence),
                stale_after_seconds=10.0,
            )
        )

    def _publish_profile_changed(self, old_profile: str, new_profile: str, confidence: float, reason: str) -> None:
        if self.event_bus is None or not hasattr(self.event_bus, "publish"):
            return

        self.event_bus.publish(
            PipelineEvent(
                event_type=EventType.PROFILE_CHANGED,
                source="profile_manager",
                payload={
                    "old_profile": old_profile,
                    "new_profile": new_profile,
                    "profile": new_profile,
                    "confidence": confidence,
                    "reason": reason,
                },
                priority=Priority.USEFUL_ADVICE,
                confidence=_confidence_from_float(confidence),
                stale_after_seconds=10.0,
            )
        )

    def _log_info(self, component: str, message: str, **fields: Any) -> None:
        if self.logger is not None and hasattr(self.logger, "info"):
            self.logger.info(component, message, **fields)

    def _log_profile_decision(self, profile: str, confidence: Optional[float] = None, **fields: Any) -> None:
        if self.logger is not None and hasattr(self.logger, "profile_decision"):
            self.logger.profile_decision(profile, confidence=confidence, **fields)
        elif self.logger is not None and hasattr(self.logger, "info"):
            self.logger.info("PROFILE", "Profile decision", profile=profile, confidence=confidence, **fields)

    def _log_exception(self, component: str, message: str, error: BaseException, **fields: Any) -> None:
        if self.logger is not None and hasattr(self.logger, "exception"):
            self.logger.exception(component, message, error, **fields)
        elif self.logger is not None and hasattr(self.logger, "error"):
            self.logger.error(component, f"{message}: {error}", **fields)


# ---------------------------------------------------------------------------
# Construction from config
# ---------------------------------------------------------------------------


def profile_manager_from_config(
    config: Any,
    logger: Optional[object] = None,
    event_bus: Optional[object] = None,
) -> ProfileManager:
    """Create ProfileManager from RuntimeConfig."""

    raw = getattr(config, "raw", {}) if hasattr(config, "raw") else {}
    profiles_section = raw.get("profiles", {}) if isinstance(raw, dict) else {}
    runtime_section = raw.get("runtime", {}) if isinstance(raw, dict) else {}

    active_profile = str(profiles_section.get("active", getattr(config, "active_profile", "generic")))
    fallback_profile = str(runtime_section.get("fallback_profile", getattr(config, "fallback_profile", "generic")))

    settings = ProfileManagerSettings(
        active_profile=active_profile,
        fallback_profile=fallback_profile,
        auto_detect_profile=bool(profiles_section.get("auto_detect_profile", True)),
        profile_confidence_threshold=float(profiles_section.get("profile_confidence_threshold", 0.65)),
        fallback_to_generic_when_uncertain=bool(profiles_section.get("fallback_to_generic_when_uncertain", True)),
    )

    available = profiles_section.get("available", {}) or {}
    if not isinstance(available, dict):
        available = {}

    project_root = Path(getattr(config, "project_root", Path.cwd()))
    profiles = load_profiles_from_mapping(available, project_root=project_root, logger=logger)

    if fallback_profile not in profiles:
        # Guarantee generic fallback if the config forgot to list it but the
        # expected file exists at the standard location.
        generic_path = project_root / "profiles" / "generic" / "profile.yaml"
        if generic_path.exists():
            profiles["generic"] = load_generic_profile(generic_path)

    return ProfileManager(
        profiles=profiles,
        settings=settings,
        logger=logger,
        event_bus=event_bus,
    )


def load_profiles_from_mapping(
    available: Dict[str, Any],
    project_root: Path,
    logger: Optional[object] = None,
) -> Dict[str, Profile]:
    """Load profile objects from a config mapping of name -> path."""

    profiles: Dict[str, Profile] = {}

    for name, raw_path in available.items():
        profile_name = str(name)
        path = _resolve_profile_path(raw_path, project_root)

        try:
            profile = load_profile_by_name(profile_name, path)
        except FileNotFoundError:
            _log_warning(logger, "PROFILE", "Profile file not found", profile=profile_name, path=str(path))
            continue
        except Exception as error:  # noqa: BLE001 - profile loading should report and continue
            _log_exception(logger, "PROFILE", "Profile load failed", error, profile=profile_name, path=str(path))
            continue

        profiles[profile.name] = profile
        _log_info(logger, "PROFILE", "Profile loaded", profile=profile.name, path=str(path))

    return profiles


def load_profile_by_name(name: str, path: Path) -> Profile:
    """Load a profile implementation by configured name."""

    normalized = name.lower().strip()

    if normalized == "generic":
        return load_generic_profile(path)

    if normalized == "league":
        from profiles.league.league_profile import load_league_profile
        return load_league_profile(path)

    # Until specialized Python classes exist, unknown configured profiles can
    # still load as BaseProfile. This lets us add YAML-only profiles first.
    config = load_profile_config(path)
    return BaseProfile(config)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _resolve_profile_path(raw_path: Any, project_root: Path) -> Path:
    path = Path(str(raw_path).replace("\\", "/")).expanduser()
    if path.is_absolute():
        return path
    return (project_root / path).resolve()


def _confidence_from_float(value: float) -> Confidence:
    if value >= 0.9:
        return Confidence.CONFIRMED
    if value >= 0.7:
        return Confidence.HIGH
    if value >= 0.4:
        return Confidence.MEDIUM
    if value > 0:
        return Confidence.LOW
    return Confidence.UNKNOWN


def _log_info(logger: Optional[object], component: str, message: str, **fields: Any) -> None:
    if logger is not None and hasattr(logger, "info"):
        logger.info(component, message, **fields)


def _log_warning(logger: Optional[object], component: str, message: str, **fields: Any) -> None:
    if logger is not None and hasattr(logger, "warning"):
        logger.warning(component, message, **fields)


def _log_exception(
    logger: Optional[object],
    component: str,
    message: str,
    error: BaseException,
    **fields: Any,
) -> None:
    if logger is not None and hasattr(logger, "exception"):
        logger.exception(component, message, error, **fields)
    elif logger is not None and hasattr(logger, "error"):
        logger.error(component, f"{message}: {error}", **fields)


# ---------------------------------------------------------------------------
# Optional smoke test
# ---------------------------------------------------------------------------


if __name__ == "__main__":
    root = Path.cwd()
    mapping = {"generic": "profiles/generic/profile.yaml"}
    loaded = load_profiles_from_mapping(mapping, root)
    manager = ProfileManager(loaded)

    context = {
        "visible_app_or_game": "Unknown Game",
        "screen_mode": "main_menu",
        "visual_caption": "A game menu is visible with a start button.",
    }

    print("profiles:", manager.names())
    print("active:", manager.active_profile().name)
    print("best:", manager.detect_best_profile(context))
    print("intent:", manager.classify_intent("Jinx, what do you see?", context))
