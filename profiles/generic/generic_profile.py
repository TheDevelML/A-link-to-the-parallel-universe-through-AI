"""
AI Commentator v3.0
profiles/generic/generic_profile.py

Purpose:
    Implement the generic universal fallback profile.

Why this exists:
    The generic profile is what the assistant uses when no specialized game/app
    profile is active. It should be cautious, useful, and universal. It can read
    broad event terms and intent phrases from profiles/generic/profile.yaml, but
    it must not make confident game-specific claims.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import re

from core.events import Priority, ScreenMode, UniversalGameEvent, UserIntent
from profiles.base import (
    BaseProfile,
    IntentHint,
    ProfileConfig,
    ProfileDetectionResult,
    ResponseGuidance,
    VisualPromptSpec,
    load_profile_config,
)


class GenericProfile(BaseProfile):
    """
    Universal fallback profile for unknown games and desktop contexts.

    This profile should always be safe to use. Its job is not to be deeply smart
    about a particular game. Its job is to keep the pipeline functional and
    honest when no specialized profile is available.
    """

    def __init__(self, config: ProfileConfig) -> None:
        super().__init__(config)
        self.intent_phrases = _normalize_phrase_map(config.raw.get("intent_phrases", {}))
        self.visual_prompt_raw = dict(config.raw.get("visual_prompt", {}) or {})
        self.safety = dict(config.raw.get("safety", {}) or {})

    # ------------------------------------------------------------------
    # Detection
    # ------------------------------------------------------------------

    def detect(self, context: Dict[str, Any]) -> ProfileDetectionResult:
        """
        Generic profile is always available, but should usually have modest
        confidence so specialized profiles can beat it when they have evidence.
        """

        base = super().detect(context)
        screen_mode = str(context.get("screen_mode", "unknown"))
        visible_app = str(context.get("visible_app_or_game", "unknown"))

        evidence = dict(base.evidence)
        evidence.update(
            {
                "screen_mode": screen_mode,
                "visible_app_or_game": visible_app,
                "fallback_profile": True,
            }
        )

        if base.confidence > 0:
            return ProfileDetectionResult(
                profile_name=self.name,
                confidence=min(0.7, base.confidence),
                reason="generic profile matched broad fallback terms",
                evidence=evidence,
            )

        # If no specialized profile matches, generic should still be usable.
        return ProfileDetectionResult(
            profile_name=self.name,
            confidence=0.25,
            reason="generic fallback is always available",
            evidence=evidence,
        )

    # ------------------------------------------------------------------
    # Speech and intent
    # ------------------------------------------------------------------

    def classify_intent(self, text: str, context: Dict[str, Any]) -> Optional[IntentHint]:
        """
        Use profile.yaml phrase lists first, then fall back to BaseProfile logic.
        """

        lowered = _normalize_text(text)
        if not lowered:
            return None

        phrase_hit = self._match_intent_phrase(lowered)
        if phrase_hit is not None:
            intent_name, phrase = phrase_hit
            return self._intent_hint_from_name(intent_name, phrase)

        return super().classify_intent(text, context)

    def _match_intent_phrase(self, lowered_text: str) -> Optional[Tuple[str, str]]:
        for intent_name, phrases in self.intent_phrases.items():
            for phrase in phrases:
                if phrase and phrase in lowered_text:
                    return intent_name, phrase
        return None

    def _intent_hint_from_name(self, intent_name: str, phrase: str) -> IntentHint:
        if intent_name == "screen_question":
            return IntentHint(
                intent=UserIntent.SCREEN_QUESTION,
                priority=Priority.USEFUL_ADVICE,
                confidence=0.8,
                reason=f"matched generic screen question phrase: {phrase}",
                needs_fresh_vision=True,
            )

        if intent_name == "gameplay_advice":
            return IntentHint(
                intent=UserIntent.GAMEPLAY_ADVICE,
                priority=Priority.USEFUL_ADVICE,
                confidence=0.7,
                reason=f"matched generic gameplay advice phrase: {phrase}",
                needs_fresh_vision=True,
                needs_profile_knowledge=False,
            )

        if intent_name == "system_command":
            return IntentHint(
                intent=UserIntent.SYSTEM_COMMAND,
                priority=Priority.SYSTEM_COMMAND,
                confidence=0.75,
                reason=f"matched generic system command phrase: {phrase}",
            )

        if intent_name == "stop_or_mute":
            return IntentHint(
                intent=UserIntent.STOP_OR_MUTE,
                priority=Priority.SYSTEM_COMMAND,
                confidence=0.95,
                reason=f"matched generic stop/mute phrase: {phrase}",
            )

        return IntentHint(
            intent=UserIntent.UNKNOWN,
            priority=Priority.NORMAL,
            confidence=0.4,
            reason=f"matched unknown generic intent bucket: {intent_name}",
        )

    # ------------------------------------------------------------------
    # Visual support
    # ------------------------------------------------------------------

    def visual_prompt_spec(self, context: Dict[str, Any]) -> VisualPromptSpec:
        raw = self.visual_prompt_raw

        return VisualPromptSpec(
            profile_name=self.name,
            extra_instructions=str(raw.get("extra_instructions", "")).strip()
            or (
                "Use generic screen awareness. Describe visible facts only. "
                "Use unknown when the game/app or mechanics are unclear."
            ),
            extra_schema_fields=_string_dict(raw.get("extra_schema_fields", {})),
            important_regions=_string_dict(raw.get("important_regions", {})),
            event_vocabulary=_string_list(raw.get("event_vocabulary", [])),
        )

    def map_visual_event(self, visual_state: Dict[str, Any]) -> UniversalGameEvent | str:
        """
        Map generic visual text/caption to universal events using profile.yaml.
        """

        explicit = super().map_visual_event(visual_state)
        if explicit != UniversalGameEvent.NONE:
            return explicit

        haystack = _visual_text(visual_state)
        if not haystack:
            return UniversalGameEvent.NONE

        best_event = UniversalGameEvent.NONE
        best_score = 0

        for event_name, terms in self.config.event_terms.items():
            score = 0
            for term in terms:
                normalized_term = _normalize_text(term)
                if normalized_term and normalized_term in haystack:
                    score += max(1, len(normalized_term.split()))

            if score > best_score:
                best_score = score
                best_event = _event_from_name(event_name)

        if best_score <= 0:
            return UniversalGameEvent.NONE

        return best_event

    def infer_screen_mode(self, visual_state: Dict[str, Any]) -> str:
        """
        Infer a broad screen mode from generic visible text/caption.

        This does not replace the VLM's screen_mode field. It is a fallback when
        the VLM returns unknown or inconsistent output.
        """

        current = str(visual_state.get("screen_mode", "unknown") or "unknown").lower()
        if current and current != ScreenMode.UNKNOWN.value:
            return current

        text = _visual_text(visual_state)

        checks = [
            (ScreenMode.SETTINGS.value, ("settings", "options", "graphics", "audio", "controls")),
            (ScreenMode.LOADING.value, ("loading", "connecting", "please wait")),
            (ScreenMode.LOBBY.value, ("lobby", "party", "queue", "match found", "ready")),
            (ScreenMode.INVENTORY_OR_SHOP.value, ("inventory", "shop", "equipment", "items")),
            (ScreenMode.PAUSE_MENU.value, ("paused", "resume", "pause menu")),
            (ScreenMode.DEATH_OR_FAILURE.value, ("you died", "game over", "failed", "defeat")),
            (ScreenMode.VICTORY_OR_SUCCESS.value, ("victory", "level complete", "mission complete", "success")),
            (ScreenMode.DIALOGUE_OR_CUTSCENE.value, ("subtitle", "dialogue", "conversation", "cutscene")),
        ]

        for mode, terms in checks:
            if any(term in text for term in terms):
                return mode

        if text:
            return ScreenMode.ACTIVE_GAMEPLAY.value

        return ScreenMode.UNKNOWN.value

    # ------------------------------------------------------------------
    # Response guidance
    # ------------------------------------------------------------------

    def response_guidance(self, context: Dict[str, Any]) -> ResponseGuidance:
        base = super().response_guidance(context)
        rules = dict(self.config.response_rules or {})

        screen_mode = str(context.get("screen_mode", "unknown"))
        last_intent = str(context.get("last_user_intent", "unknown"))
        tts_is_speaking = bool(context.get("tts_is_speaking", False))
        visual_confidence = str(context.get("visual_confidence", "unknown")).lower()

        if last_intent == UserIntent.STOP_OR_MUTE.value:
            return base

        if visual_confidence in ("low", "unknown") and self.safety.get("allow_silence_when_uncertain", True):
            if last_intent in ("unknown", "casual_comment") and tts_is_speaking:
                return ResponseGuidance(
                    should_respond=False,
                    priority=Priority.IDLE_BANTER,
                    response_mode="silence_uncertain",
                    needs_fresh_vision=False,
                    allow_banter=False,
                    max_sentences=0,
                    reason="generic profile is uncertain and TTS is already busy",
                )

        if screen_mode == ScreenMode.ACTIVE_GAMEPLAY.value:
            active_rules = dict(rules.get("active_gameplay", {}) or {})
            return ResponseGuidance(
                should_respond=base.should_respond,
                priority=base.priority,
                response_mode="active_gameplay",
                needs_fresh_vision=base.needs_fresh_vision,
                needs_profile_knowledge=False,
                allow_banter=bool(active_rules.get("allow_banter", False)),
                max_sentences=int(active_rules.get("max_sentences", 1)),
                reason=base.reason or "generic active gameplay guidance",
            )

        if screen_mode in (
            ScreenMode.MAIN_MENU.value,
            ScreenMode.LOBBY.value,
            ScreenMode.PAUSE_MENU.value,
            ScreenMode.SETTINGS.value,
            ScreenMode.POST_GAME.value,
        ):
            downtime_rules = dict(rules.get("menus_and_downtime", {}) or {})
            return ResponseGuidance(
                should_respond=base.should_respond,
                priority=base.priority,
                response_mode="downtime",
                needs_fresh_vision=base.needs_fresh_vision,
                needs_profile_knowledge=False,
                allow_banter=bool(downtime_rules.get("allow_banter", True)),
                max_sentences=int(downtime_rules.get("max_sentences", 2)),
                reason=base.reason or "generic downtime guidance",
            )

        return base

    # ------------------------------------------------------------------
    # Prompt helpers
    # ------------------------------------------------------------------

    def domain_context_block(self, context: Dict[str, Any]) -> str:
        return (
            "Active profile: Generic Universal Profile. "
            "Use visible facts and broad screen awareness only. "
            "Do not assume game-specific mechanics, names, builds, maps, or objectives unless the user says them or they are clearly visible. "
            "When uncertain, speak cautiously or stay general."
        )


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------


def load_generic_profile(path: str | Path) -> GenericProfile:
    """Load profiles/generic/profile.yaml and return a GenericProfile."""

    config = load_profile_config(path)
    return GenericProfile(config)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _normalize_text(text: Any) -> str:
    text = str(text or "").lower()
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _normalize_phrase_map(value: Any) -> Dict[str, List[str]]:
    if not isinstance(value, dict):
        return {}

    normalized: Dict[str, List[str]] = {}
    for key, phrases in value.items():
        if isinstance(phrases, list):
            normalized[str(key)] = [_normalize_text(phrase) for phrase in phrases if _normalize_text(phrase)]
        elif phrases:
            normalized[str(key)] = [_normalize_text(phrases)]
    return normalized


def _string_list(value: Any) -> List[str]:
    if value is None:
        return []
    if isinstance(value, list):
        return [str(item) for item in value if str(item).strip()]
    text = str(value).strip()
    return [text] if text else []


def _string_dict(value: Any) -> Dict[str, str]:
    if not isinstance(value, dict):
        return {}
    return {str(key): str(item) for key, item in value.items()}


def _visual_text(visual_state: Dict[str, Any]) -> str:
    parts: List[str] = []

    for key in (
        "visible_app_or_game",
        "screen_mode",
        "activity",
        "player_state",
        "notable_event",
        "short_caption",
        "caption",
        "ui_focus",
        "user_attention_target",
    ):
        value = visual_state.get(key)
        if value:
            parts.append(str(value))

    visible_text = visual_state.get("visible_text")
    if isinstance(visible_text, list):
        parts.extend(str(item) for item in visible_text)
    elif visible_text:
        parts.append(str(visible_text))

    profile_fields = visual_state.get("profile_fields")
    if isinstance(profile_fields, dict):
        parts.extend(str(value) for value in profile_fields.values())

    return _normalize_text("\n".join(parts))


def _event_from_name(name: str) -> UniversalGameEvent:
    normalized = str(name or "").strip().lower()
    for event in UniversalGameEvent:
        if normalized == event.value:
            return event
    try:
        return UniversalGameEvent[normalized.upper()]
    except KeyError:
        return UniversalGameEvent.UNKNOWN_NOTABLE_CHANGE


# ---------------------------------------------------------------------------
# Optional smoke test
# ---------------------------------------------------------------------------


if __name__ == "__main__":
    profile_path = Path(__file__).with_name("profile.yaml")
    profile = load_generic_profile(profile_path)

    context = {
        "visible_app_or_game": "Unknown Game",
        "screen_mode": "unknown",
        "visual_caption": "The screen says You Died with a retry button.",
        "last_user_text": "Jinx, what happened?",
        "visual_is_fresh": True,
        "visual_confidence": "medium",
        "tts_is_speaking": False,
    }

    print(profile.detect(context))
    print(profile.correct_transcript("what do you seen on screen"))
    print(profile.classify_intent("what do you see", context))
    print(profile.visual_prompt_spec(context))
    print(profile.map_visual_event({"short_caption": "The screen says You Died."}))
    print(profile.infer_screen_mode({"short_caption": "The screen says You Died."}))
    print(profile.response_guidance(context))
