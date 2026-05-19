"""
AI Commentator v3.0
intent/intent_engine.py

Purpose:
    Convert finalized user speech into USER_INTENT_DETECTED events.

Why this exists:
    STT only tells us what the user said. The rest of the pipeline needs to know
    what the user meant: casual comment, direct character address, screen question,
    advice request, system command, correction, or stop/mute request.

Design principle:
    Intent detection is lightweight and fast. It should not call an LLM by default.
    Profiles may provide domain-specific hints, but the universal engine always
    provides a safe fallback.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional
import re

from core.events import (
    Confidence,
    EventType,
    PipelineEvent,
    Priority,
    UserIntent,
    user_intent_detected,
)


@dataclass(frozen=True)
class IntentSettings:
    """Settings for the intent engine."""

    enabled: bool = True
    direct_address_requires_wake_word: bool = False
    wake_words: List[str] = field(default_factory=list)
    screen_question_phrases: List[str] = field(default_factory=list)
    advice_phrases: List[str] = field(default_factory=list)
    strategy_phrases: List[str] = field(default_factory=list)
    stop_phrases: List[str] = field(default_factory=list)
    system_command_phrases: List[str] = field(default_factory=list)
    correction_phrases: List[str] = field(default_factory=list)


@dataclass(frozen=True)
class IntentResult:
    """Normalized intent classification result."""

    intent: UserIntent
    priority: Priority
    confidence: Confidence | str
    reason: str
    needs_fresh_vision: bool = False
    needs_profile_knowledge: bool = False
    command: str = ""
    matched_phrase: str = ""

    def to_payload(self, text: str) -> Dict[str, Any]:
        return {
            "intent": self.intent.value,
            "text": text,
            "reason": self.reason,
            "needs_fresh_vision": self.needs_fresh_vision,
            "needs_profile_knowledge": self.needs_profile_knowledge,
            "command": self.command,
            "matched_phrase": self.matched_phrase,
        }


class IntentEngine:
    """
    Event-driven user intent classifier.

    It listens for SPEECH_FINALIZED and WAKE_WORD_DETECTED events, then publishes
    USER_INTENT_DETECTED. The active profile gets first chance to provide a hint,
    but universal fallback rules always exist.
    """

    def __init__(
        self,
        settings: IntentSettings,
        profile_manager: Optional[object] = None,
        runtime_state: Optional[object] = None,
        event_bus: Optional[object] = None,
        logger: Optional[object] = None,
    ) -> None:
        self.settings = settings
        self.profile_manager = profile_manager
        self.runtime_state = runtime_state
        self.event_bus = event_bus
        self.logger = logger
        self.classified_count = 0
        self.last_result: Optional[IntentResult] = None

    # ------------------------------------------------------------------
    # Event bus integration
    # ------------------------------------------------------------------

    def subscribe_to_bus(self, bus: Any) -> None:
        self.event_bus = bus
        bus.subscribe(
            "intent_engine_speech",
            (EventType.SPEECH_FINALIZED, EventType.WAKE_WORD_DETECTED),
            self.handle_event,
            include_stale=False,
        )

    def handle_event(self, event: PipelineEvent) -> None:
        if not self.settings.enabled:
            return

        if event.event_type == EventType.WAKE_WORD_DETECTED:
            text = str(event.payload.get("partial_text", ""))
            wake_word = str(event.payload.get("wake_word", ""))
            result = IntentResult(
                intent=UserIntent.DIRECT_CHARACTER_ADDRESS,
                priority=Priority.USEFUL_ADVICE,
                confidence=Confidence.HIGH,
                reason="wake_word_detected",
                needs_fresh_vision=False,
                matched_phrase=wake_word,
            )
            self._publish_result(result, text=text, parent=event)
            return

        if event.event_type == EventType.SPEECH_FINALIZED:
            text = str(event.payload.get("corrected_text") or event.payload.get("text") or "")
            result = self.classify(text)
            self._publish_result(result, text=text, parent=event)

    # ------------------------------------------------------------------
    # Classification
    # ------------------------------------------------------------------

    def classify(self, text: str) -> IntentResult:
        cleaned = _normalize_text(text)
        context = self._safe_prompt_context()
        context["last_user_text"] = text

        profile_hint = self._profile_hint(text, context)
        if profile_hint is not None:
            result = _intent_result_from_profile_hint(profile_hint)
            self.last_result = result
            self.classified_count += 1
            self._log_info(
                "INTENT",
                "Intent classified by profile",
                text=text,
                intent=result.intent.value,
                reason=result.reason,
            )
            return result

        result = self._classify_universal(cleaned, original_text=text)
        self.last_result = result
        self.classified_count += 1
        self._log_info(
            "INTENT",
            "Intent classified",
            text=text,
            intent=result.intent.value,
            reason=result.reason,
        )
        return result

    def _classify_universal(self, cleaned: str, original_text: str) -> IntentResult:
        if not cleaned:
            return IntentResult(
                intent=UserIntent.UNKNOWN,
                priority=Priority.IGNORE,
                confidence=Confidence.LOW,
                reason="empty_text",
            )

        wake = self._matched_wake_word(cleaned)
        if wake:
            # Direct address can combine with another intent. Choose the stronger
            # intent if the rest of the phrase asks for something specific.
            without_wake = _normalize_text(cleaned.replace(wake.lower(), " "))

            if self._match_any(without_wake, self.settings.stop_phrases):
                phrase = self._match_any(without_wake, self.settings.stop_phrases) or wake
                return IntentResult(
                    intent=UserIntent.STOP_OR_MUTE,
                    priority=Priority.SYSTEM_COMMAND,
                    confidence=Confidence.CONFIRMED,
                    reason="wake_word_plus_stop_command",
                    command="stop_or_mute",
                    matched_phrase=phrase,
                )

            if self._match_any(without_wake, self.settings.screen_question_phrases):
                phrase = self._match_any(without_wake, self.settings.screen_question_phrases) or wake
                return IntentResult(
                    intent=UserIntent.SCREEN_QUESTION,
                    priority=Priority.USEFUL_ADVICE,
                    confidence=Confidence.HIGH,
                    reason="wake_word_plus_screen_question",
                    needs_fresh_vision=True,
                    matched_phrase=phrase,
                )

            if self._match_any(without_wake, self.settings.advice_phrases):
                phrase = self._match_any(without_wake, self.settings.advice_phrases) or wake
                return IntentResult(
                    intent=UserIntent.GAMEPLAY_ADVICE,
                    priority=Priority.USEFUL_ADVICE,
                    confidence=Confidence.HIGH,
                    reason="wake_word_plus_advice_request",
                    needs_fresh_vision=True,
                    needs_profile_knowledge=True,
                    matched_phrase=phrase,
                )

            if self._match_any(without_wake, self.settings.strategy_phrases):
                phrase = self._match_any(without_wake, self.settings.strategy_phrases) or wake
                return IntentResult(
                    intent=UserIntent.BUILD_OR_STRATEGY_ADVICE,
                    priority=Priority.USEFUL_ADVICE,
                    confidence=Confidence.HIGH,
                    reason="wake_word_plus_strategy_request",
                    needs_fresh_vision=True,
                    needs_profile_knowledge=True,
                    matched_phrase=phrase,
                )

            return IntentResult(
                intent=UserIntent.DIRECT_CHARACTER_ADDRESS,
                priority=Priority.USEFUL_ADVICE,
                confidence=Confidence.HIGH,
                reason="wake_word_in_final_transcript",
                matched_phrase=wake,
            )

        phrase = self._match_any(cleaned, self.settings.stop_phrases)
        if phrase:
            return IntentResult(
                intent=UserIntent.STOP_OR_MUTE,
                priority=Priority.SYSTEM_COMMAND,
                confidence=Confidence.CONFIRMED,
                reason="matched_stop_or_mute_phrase",
                command="stop_or_mute",
                matched_phrase=phrase,
            )

        phrase = self._match_any(cleaned, self.settings.system_command_phrases)
        if phrase:
            return IntentResult(
                intent=UserIntent.SYSTEM_COMMAND,
                priority=Priority.SYSTEM_COMMAND,
                confidence=Confidence.HIGH,
                reason="matched_system_command_phrase",
                command=_command_from_phrase(phrase),
                matched_phrase=phrase,
            )

        phrase = self._match_any(cleaned, self.settings.correction_phrases)
        if phrase:
            return IntentResult(
                intent=UserIntent.CORRECTION,
                priority=Priority.NORMAL,
                confidence=Confidence.MEDIUM,
                reason="matched_correction_phrase",
                matched_phrase=phrase,
            )

        phrase = self._match_any(cleaned, self.settings.screen_question_phrases)
        if phrase:
            return IntentResult(
                intent=UserIntent.SCREEN_QUESTION,
                priority=Priority.USEFUL_ADVICE,
                confidence=Confidence.HIGH,
                reason="matched_screen_question_phrase",
                needs_fresh_vision=True,
                matched_phrase=phrase,
            )

        phrase = self._match_any(cleaned, self.settings.strategy_phrases)
        if phrase:
            return IntentResult(
                intent=UserIntent.BUILD_OR_STRATEGY_ADVICE,
                priority=Priority.USEFUL_ADVICE,
                confidence=Confidence.MEDIUM,
                reason="matched_strategy_phrase",
                needs_fresh_vision=True,
                needs_profile_knowledge=True,
                matched_phrase=phrase,
            )

        phrase = self._match_any(cleaned, self.settings.advice_phrases)
        if phrase:
            return IntentResult(
                intent=UserIntent.GAMEPLAY_ADVICE,
                priority=Priority.USEFUL_ADVICE,
                confidence=Confidence.MEDIUM,
                reason="matched_advice_phrase",
                needs_fresh_vision=True,
                needs_profile_knowledge=True,
                matched_phrase=phrase,
            )

        if _looks_like_question(cleaned):
            return IntentResult(
                intent=UserIntent.CASUAL_COMMENT,
                priority=Priority.NORMAL,
                confidence=Confidence.MEDIUM,
                reason="question_without_specific_domain_intent",
            )

        return IntentResult(
            intent=UserIntent.CASUAL_COMMENT,
            priority=Priority.NORMAL,
            confidence=Confidence.MEDIUM,
            reason="default_casual_comment",
        )

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _profile_hint(self, text: str, context: Dict[str, Any]) -> Optional[Any]:
        if self.profile_manager is None or not hasattr(self.profile_manager, "classify_intent"):
            return None
        try:
            return self.profile_manager.classify_intent(text, context)
        except Exception as error:  # noqa: BLE001
            self._log_exception("INTENT", "Profile intent classification failed", error, text=text)
            return None

    def _safe_prompt_context(self) -> Dict[str, Any]:
        if self.runtime_state is not None and hasattr(self.runtime_state, "prompt_context"):
            try:
                return dict(self.runtime_state.prompt_context())
            except Exception as error:  # noqa: BLE001
                self._log_exception("INTENT", "Failed to read runtime context", error)
        return {}

    def _matched_wake_word(self, cleaned: str) -> str:
        for wake in self.settings.wake_words:
            wake_clean = _normalize_text(wake)
            if wake_clean and re.search(rf"\b{re.escape(wake_clean)}\b", cleaned):
                return wake
        return ""

    @staticmethod
    def _match_any(cleaned: str, phrases: List[str]) -> str:
        for phrase in phrases:
            phrase_clean = _normalize_text(phrase)
            if phrase_clean and phrase_clean in cleaned:
                return phrase
        return ""

    def _publish_result(self, result: IntentResult, text: str, parent: PipelineEvent) -> None:
        payload = result.to_payload(text)

        # These keys are passed explicitly to user_intent_detected(). If they
        # remain in **payload, Python receives duplicate keyword arguments.
        payload.pop("intent", None)
        payload.pop("text", None)

        event = user_intent_detected(
            intent=result.intent,
            source="intent_engine",
            text=text,
            priority=result.priority,
            confidence=result.confidence,
            **payload,
        )
        event.parent_id = parent.event_id

        if self.event_bus is not None and hasattr(self.event_bus, "publish"):
            self.event_bus.publish(event)

    def stats(self) -> Dict[str, Any]:
        return {
            "enabled": self.settings.enabled,
            "classified_count": self.classified_count,
            "last_result": self.last_result.to_payload("") if self.last_result else None,
        }

    # ------------------------------------------------------------------
    # Logging
    # ------------------------------------------------------------------

    def _log_info(self, component: str, message: str, **fields: Any) -> None:
        if self.logger is not None and hasattr(self.logger, "info"):
            self.logger.info(component, message, **fields)

    def _log_exception(self, component: str, message: str, error: BaseException, **fields: Any) -> None:
        if self.logger is not None and hasattr(self.logger, "exception"):
            self.logger.exception(component, message, error, **fields)
        elif self.logger is not None and hasattr(self.logger, "error"):
            self.logger.error(component, f"{message}: {error}", **fields)


# ---------------------------------------------------------------------------
# Conversion helpers
# ---------------------------------------------------------------------------


def _intent_result_from_profile_hint(hint: Any) -> IntentResult:
    intent = _intent_from_value(getattr(hint, "intent", UserIntent.UNKNOWN))
    priority = getattr(hint, "priority", Priority.NORMAL)
    if not isinstance(priority, Priority):
        priority = Priority(int(priority)) if str(priority).isdigit() else Priority.NORMAL

    confidence_score = float(getattr(hint, "confidence", 0.5) or 0.5)
    confidence = _confidence_from_float(confidence_score)

    return IntentResult(
        intent=intent,
        priority=priority,
        confidence=confidence,
        reason=str(getattr(hint, "reason", "profile_hint")),
        needs_fresh_vision=bool(getattr(hint, "needs_fresh_vision", False)),
        needs_profile_knowledge=bool(getattr(hint, "needs_profile_knowledge", False)),
    )


def _intent_from_value(value: Any) -> UserIntent:
    if isinstance(value, UserIntent):
        return value
    text = str(value).strip().lower()
    for intent in UserIntent:
        if text == intent.value:
            return intent
    try:
        return UserIntent[text.upper()]
    except KeyError:
        return UserIntent.UNKNOWN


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


def _normalize_text(text: Any) -> str:
    cleaned = str(text or "").lower()
    cleaned = re.sub(r"[^a-z0-9'\s]", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def _looks_like_question(cleaned: str) -> bool:
    starters = ("what", "why", "how", "when", "where", "who", "should", "can", "could", "do", "does", "is", "are")
    return cleaned.startswith(starters) or "?" in cleaned


def _command_from_phrase(phrase: str) -> str:
    cleaned = _normalize_text(phrase)
    if "fast" in cleaned:
        return "set_tts_fast"
    if "quality" in cleaned:
        return "set_tts_quality"
    if "debug" in cleaned:
        return "set_debug_mode"
    if "don't use vision" in cleaned or "dont use vision" in cleaned:
        return "disable_vision"
    if "use vision" in cleaned or "look at the screen" in cleaned:
        return "enable_or_request_vision"
    return cleaned.replace(" ", "_")


# ---------------------------------------------------------------------------
# Construction from config
# ---------------------------------------------------------------------------


def intent_settings_from_config(config: Any) -> IntentSettings:
    raw = getattr(config, "raw", {}) if hasattr(config, "raw") else {}
    intent = raw.get("intent", {}) if isinstance(raw, dict) else {}
    stt = raw.get("stt", {}) if isinstance(raw, dict) else {}

    return IntentSettings(
        enabled=bool(intent.get("enabled", True)),
        wake_words=[str(item) for item in stt.get("wake_words", [])],
        screen_question_phrases=[
            "what do you see",
            "what's on screen",
            "whats on screen",
            "look at this",
            "do you see",
            "what is happening",
            "what's happening",
            "what am i looking at",
            "look at the screen",
        ],
        advice_phrases=[
            "what should i do",
            "where should i go",
            "help me",
            "any advice",
            "what's the move",
            "what do i do",
            "should i",
        ],
        strategy_phrases=[
            "what should i build",
            "what build",
            "which item",
            "what item",
            "what strategy",
            "how should i play",
            "what loadout",
            "which weapon",
        ],
        stop_phrases=[
            "stop talking",
            "be quiet",
            "mute",
            "pause commentary",
            "stop commentary",
            "shut up",
            "quiet for a second",
        ],
        system_command_phrases=[
            "fast mode",
            "quality mode",
            "debug mode",
            "use vision",
            "don't use vision",
            "dont use vision",
            "look at the screen",
        ],
        correction_phrases=[
            "no i said",
            "that's not what i said",
            "thats not what i said",
            "you heard me wrong",
            "i meant",
            "correction",
        ],
    )


def intent_engine_from_config(
    config: Any,
    profile_manager: Optional[object] = None,
    runtime_state: Optional[object] = None,
    event_bus: Optional[object] = None,
    logger: Optional[object] = None,
) -> IntentEngine:
    return IntentEngine(
        settings=intent_settings_from_config(config),
        profile_manager=profile_manager,
        runtime_state=runtime_state,
        event_bus=event_bus,
        logger=logger,
    )


# ---------------------------------------------------------------------------
# Optional smoke test
# ---------------------------------------------------------------------------


if __name__ == "__main__":
    engine = IntentEngine(IntentSettings(wake_words=["Jinx"]))
    for sample in [
        "Jinx, what do you see?",
        "what should I do here",
        "stop talking",
        "I meant the other door",
        "that was crazy",
    ]:
        print(sample, "=>", engine.classify(sample))
