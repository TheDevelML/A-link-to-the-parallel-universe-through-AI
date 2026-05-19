"""
AI Commentator v3.0
perception/perception_manager.py

Purpose:
    Decide when to use cached visual state and when to call the VLM.

Why this exists:
    VLM calls are expensive. The old prototype called fresh vision too often,
    which added several seconds to many replies. v3.0 uses a cache-first policy:
    reuse fresh visual state for casual speech, and call the VLM only when needed.

Responsibilities:
    - Listen for speech, wake-word, and visual request events
    - Decide whether cached vision is good enough
    - Call VLMClient only when policy says fresh vision is needed
    - Publish VISUAL_STATE_UPDATED events
    - Map visual state to universal game events through ProfileManager
    - Publish GAME_EVENT_DETECTED events when notable visual events are found
"""

from __future__ import annotations

from dataclasses import dataclass, field
from threading import Lock, Thread
from typing import Any, Dict, Iterable, List, Optional
import time

from core.events import (
    Confidence,
    EventType,
    PipelineEvent,
    Priority,
    UniversalGameEvent,
    game_event_detected,
    visual_state_updated,
)
from perception.vlm_client import VLMClient, VLMClientError
from perception.visual_schema import VisualStateResult


@dataclass(frozen=True)
class PerceptionSettings:
    """Settings controlling cache-first perception behavior."""

    mode: str = "hybrid_cache_first"
    universal_first: bool = True
    profile_enrichment: bool = True
    caption_history_length: int = 5
    max_caption_age_seconds: float = 14.0
    fresh_enough_seconds: float = 4.0
    call_fresh_vlm_when: List[str] = field(default_factory=list)
    skip_fresh_vlm_when: List[str] = field(default_factory=list)


@dataclass(frozen=True)
class PerceptionDecision:
    """Decision about whether to use cached vision or call fresh VLM."""

    use_fresh_vlm: bool
    reason: str
    priority: Priority = Priority.NORMAL
    request_reason: str = "unspecified"
    parent_event_id: Optional[str] = None
    context: Dict[str, Any] = field(default_factory=dict)


class PerceptionManager:
    """
    Cache-first visual perception coordinator.

    This manager is intentionally policy-driven. It should not become a game
    profile itself. It asks ProfileManager for prompt additions and event mapping.
    """

    def __init__(
        self,
        settings: PerceptionSettings,
        vlm_client: VLMClient,
        screen_capture: Any,
        runtime_state: Any,
        profile_manager: Any,
        event_bus: Optional[object] = None,
        logger: Optional[object] = None,
    ) -> None:
        self.settings = settings
        self.vlm_client = vlm_client
        self.screen_capture = screen_capture
        self.runtime_state = runtime_state
        self.profile_manager = profile_manager
        self.event_bus = event_bus
        self.logger = logger

        self._vlm_lock = Lock()
        self.requests_started = 0
        self.requests_succeeded = 0
        self.requests_failed = 0
        self.cache_hits = 0
        self.cache_misses = 0
        self.last_error = ""

    # ------------------------------------------------------------------
    # Event bus integration
    # ------------------------------------------------------------------

    def subscribe_to_bus(self, bus: Any) -> None:
        self.event_bus = bus

        bus.subscribe(
            "perception_speech_handler",
            (
                EventType.SPEECH_FINALIZED,
                EventType.WAKE_WORD_DETECTED,
                EventType.VISUAL_STATE_REQUESTED,
            ),
            self.handle_event,
            include_stale=False,
        )

    def handle_event(self, event: PipelineEvent) -> None:
        """React to events that may need visual context."""

        decision = self.decide_for_event(event)

        if not decision.use_fresh_vlm:
            self.cache_hits += 1
            self._log_vlm_cache_decision(
                "cache_used",
                reason=decision.reason,
                event_type=event.event_type.value,
                event_id=event.event_id,
            )
            self._publish(
                event.child(
                    EventType.VISUAL_CACHE_USED,
                    source="perception_manager",
                    payload={
                        "reason": decision.reason,
                        "visual_context": self._safe_prompt_context(),
                    },
                    priority=decision.priority,
                    confidence=Confidence.CONFIRMED,
                    stale_after_seconds=5.0,
                )
            )
            return

        self.cache_misses += 1
        self._log_vlm_cache_decision(
            "fresh_vlm_requested",
            reason=decision.reason,
            event_type=event.event_type.value,
            event_id=event.event_id,
        )
        self._publish(
            event.child(
                EventType.VISUAL_CACHE_MISS,
                source="perception_manager",
                payload={"reason": decision.reason},
                priority=decision.priority,
                confidence=Confidence.CONFIRMED,
                stale_after_seconds=5.0,
            )
        )

        # Run the VLM call in a worker thread so event dispatch is not blocked.
        Thread(
            target=self.refresh_visual_state,
            kwargs={
                "request_reason": decision.request_reason,
                "priority": decision.priority,
                "parent_event_id": decision.parent_event_id,
                "context": decision.context,
            },
            name="PerceptionVLMRefresh",
            daemon=True,
        ).start()

    # ------------------------------------------------------------------
    # Decision policy
    # ------------------------------------------------------------------

    def decide_for_event(self, event: PipelineEvent) -> PerceptionDecision:
        context = self._safe_prompt_context()
        context["trigger_event_type"] = event.event_type.value
        context["trigger_event_id"] = event.event_id

        visual_is_fresh = bool(context.get("visual_is_fresh", False))
        screen_mode = str(context.get("screen_mode", "unknown"))
        text = _event_text(event)
        lowered = text.lower()

        if event.event_type == EventType.VISUAL_STATE_REQUESTED:
            return PerceptionDecision(
                use_fresh_vlm=True,
                reason="explicit_visual_state_request",
                priority=event.priority,
                request_reason="explicit_visual_state_request",
                parent_event_id=event.event_id,
                context=context,
            )

        if event.event_type == EventType.WAKE_WORD_DETECTED:
            # Wake words do not always need fresh vision, but if visual context is
            # stale we refresh early so direct interaction has current context.
            return PerceptionDecision(
                use_fresh_vlm=not visual_is_fresh,
                reason="wake_word_with_stale_cache" if not visual_is_fresh else "wake_word_cache_fresh",
                priority=Priority.USEFUL_ADVICE,
                request_reason="wake_word",
                parent_event_id=event.event_id,
                context=context,
            )

        if event.event_type == EventType.SPEECH_FINALIZED:
            if _asks_about_screen(lowered):
                return PerceptionDecision(
                    use_fresh_vlm=True,
                    reason="user_asked_about_screen",
                    priority=Priority.USEFUL_ADVICE,
                    request_reason="user_screen_question",
                    parent_event_id=event.event_id,
                    context=context,
                )

            if _asks_for_advice(lowered) and not visual_is_fresh:
                return PerceptionDecision(
                    use_fresh_vlm=True,
                    reason="advice_request_with_stale_cache",
                    priority=Priority.USEFUL_ADVICE,
                    request_reason="advice_request_stale_cache",
                    parent_event_id=event.event_id,
                    context=context,
                )

            if screen_mode == "unknown" and not visual_is_fresh:
                return PerceptionDecision(
                    use_fresh_vlm=True,
                    reason="screen_mode_unknown_and_cache_stale",
                    priority=Priority.NORMAL,
                    request_reason="unknown_screen_mode",
                    parent_event_id=event.event_id,
                    context=context,
                )

            return PerceptionDecision(
                use_fresh_vlm=False,
                reason="speech_can_use_cached_visual_context",
                priority=event.priority,
                request_reason="speech_cache_hit",
                parent_event_id=event.event_id,
                context=context,
            )

        return PerceptionDecision(
            use_fresh_vlm=False,
            reason="event_does_not_require_visual_refresh",
            priority=event.priority,
            request_reason="not_needed",
            parent_event_id=event.event_id,
            context=context,
        )

    # ------------------------------------------------------------------
    # VLM refresh
    # ------------------------------------------------------------------

    def refresh_visual_state(
        self,
        request_reason: str = "manual",
        priority: Priority = Priority.NORMAL,
        parent_event_id: Optional[str] = None,
        context: Optional[Dict[str, Any]] = None,
    ) -> Optional[VisualStateResult]:
        """Call the VLM and publish visual/game events."""

        if not self._vlm_lock.acquire(blocking=False):
            self._log_info("PERCEPTION", "VLM refresh skipped because another refresh is running", reason=request_reason)
            return None

        try:
            self.requests_started += 1
            context = context or self._safe_prompt_context()

            frame = self.screen_capture.latest_frame(max_age_seconds=self.settings.max_caption_age_seconds)
            if frame is None:
                self.requests_failed += 1
                self.last_error = "No recent frame available for VLM."
                self._log_warning("PERCEPTION", self.last_error, reason=request_reason)
                return None

            image_b64 = self.screen_capture.latest_frame_b64_for_vlm(max_age_seconds=self.settings.max_caption_age_seconds)
            if not image_b64:
                self.requests_failed += 1
                self.last_error = "Failed to encode latest frame for VLM."
                self._log_warning("PERCEPTION", self.last_error, reason=request_reason, frame_id=frame.frame_id)
                return None

            profile_spec = self.profile_manager.visual_prompt_spec(context)
            response = self.vlm_client.analyze_frame(
                image_b64=image_b64,
                profile_spec=profile_spec,
                context=context,
                request_reason=request_reason,
                frame_id=frame.frame_id,
            )

            result = self._enrich_result(response.result)
            self.requests_succeeded += 1

            visual_event = visual_state_updated(
                source="perception_manager",
                visible_app_or_game=result.visible_app_or_game,
                screen_mode=result.screen_mode,
                short_caption=result.short_caption,
                confidence=result.confidence,
                activity=result.activity,
                visible_text=result.visible_text,
                player_state=result.player_state,
                notable_event=result.notable_event,
                urgency=result.urgency,
                profile_fields=result.profile_fields,
                raw=result.raw,
                parse_warnings=result.parse_warnings,
                request_reason=request_reason,
                frame_id=frame.frame_id,
                vlm_duration_seconds=response.duration_seconds,
            )
            visual_event.priority = priority
            visual_event.parent_id = parent_event_id
            self._publish(visual_event)

            self._maybe_publish_game_event(result, parent_event_id=visual_event.event_id)
            return result

        except VLMClientError as error:
            self.requests_failed += 1
            self.last_error = str(error)
            self._log_exception("PERCEPTION", "VLM refresh failed", error, reason=request_reason)
            return None
        except Exception as error:  # noqa: BLE001
            self.requests_failed += 1
            self.last_error = str(error)
            self._log_exception("PERCEPTION", "Unexpected perception refresh failure", error, reason=request_reason)
            return None
        finally:
            self._vlm_lock.release()

    def _enrich_result(self, result: VisualStateResult) -> VisualStateResult:
        """Let the active profile map/adjust generic visual information."""

        result_dict = result.to_dict()

        try:
            mapped_event = self.profile_manager.map_visual_event(result_dict)
        except Exception as error:  # noqa: BLE001
            self._log_exception("PERCEPTION", "Profile visual event mapping failed", error)
            mapped_event = result.notable_event

        event_value = mapped_event.value if isinstance(mapped_event, UniversalGameEvent) else str(mapped_event)

        # If the VLM already gave a valid event, keep it unless the profile found
        # something more specific than none.
        notable_event = result.notable_event
        if notable_event == UniversalGameEvent.NONE.value and event_value:
            notable_event = event_value

        return VisualStateResult(
            visible_app_or_game=result.visible_app_or_game,
            screen_mode=result.screen_mode,
            activity=result.activity,
            visible_text=result.visible_text,
            player_state=result.player_state,
            notable_event=notable_event,
            urgency=result.urgency,
            confidence=result.confidence,
            short_caption=result.short_caption,
            profile_fields=result.profile_fields,
            raw=result.raw,
            parse_warnings=result.parse_warnings,
        )

    def _maybe_publish_game_event(self, result: VisualStateResult, parent_event_id: Optional[str]) -> None:
        if not result.notable_event or result.notable_event == UniversalGameEvent.NONE.value:
            return

        priority = _priority_from_urgency(result.urgency)
        event = game_event_detected(
            event_category=result.notable_event,
            source="perception_manager",
            description=result.short_caption,
            priority=priority,
            confidence=result.confidence,
            screen_mode=result.screen_mode,
            visible_app_or_game=result.visible_app_or_game,
            player_state=result.player_state,
        )
        event.parent_id = parent_event_id
        self._publish(event)

    # ------------------------------------------------------------------
    # Utility
    # ------------------------------------------------------------------

    def _safe_prompt_context(self) -> Dict[str, Any]:
        if self.runtime_state is not None and hasattr(self.runtime_state, "prompt_context"):
            try:
                return dict(self.runtime_state.prompt_context())
            except Exception as error:  # noqa: BLE001
                self._log_exception("PERCEPTION", "Failed to read runtime prompt context", error)
        return {}

    def stats(self) -> Dict[str, Any]:
        return {
            "requests_started": self.requests_started,
            "requests_succeeded": self.requests_succeeded,
            "requests_failed": self.requests_failed,
            "cache_hits": self.cache_hits,
            "cache_misses": self.cache_misses,
            "last_error": self.last_error,
            "vlm_client": self.vlm_client.stats() if hasattr(self.vlm_client, "stats") else None,
        }

    # ------------------------------------------------------------------
    # Logging/event helpers
    # ------------------------------------------------------------------

    def _publish(self, event: PipelineEvent) -> None:
        if self.event_bus is not None and hasattr(self.event_bus, "publish"):
            self.event_bus.publish(event)

    def _log_info(self, component: str, message: str, **fields: Any) -> None:
        if self.logger is not None and hasattr(self.logger, "info"):
            self.logger.info(component, message, **fields)

    def _log_warning(self, component: str, message: str, **fields: Any) -> None:
        if self.logger is not None and hasattr(self.logger, "warning"):
            self.logger.warning(component, message, **fields)

    def _log_exception(self, component: str, message: str, error: BaseException, **fields: Any) -> None:
        if self.logger is not None and hasattr(self.logger, "exception"):
            self.logger.exception(component, message, error, **fields)
        elif self.logger is not None and hasattr(self.logger, "error"):
            self.logger.error(component, f"{message}: {error}", **fields)

    def _log_vlm_cache_decision(self, decision: str, **fields: Any) -> None:
        if self.logger is not None and hasattr(self.logger, "vlm_cache_decision"):
            self.logger.vlm_cache_decision(decision, **fields)
        elif self.logger is not None and hasattr(self.logger, "debug"):
            self.logger.debug("PERCEPTION", "VLM cache decision", decision=decision, **fields)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _event_text(event: PipelineEvent) -> str:
    payload = event.payload or {}
    return str(
        payload.get("corrected_text")
        or payload.get("text")
        or payload.get("partial_text")
        or payload.get("message")
        or ""
    )


def _asks_about_screen(text: str) -> bool:
    phrases = (
        "what do you see",
        "what's on screen",
        "whats on screen",
        "look at this",
        "do you see",
        "what is happening",
        "what's happening",
        "what am i looking at",
        "look at the screen",
    )
    return any(phrase in text for phrase in phrases)


def _asks_for_advice(text: str) -> bool:
    phrases = (
        "what should i do",
        "where should i go",
        "help me",
        "any advice",
        "what's the move",
        "what do i do",
        "should i",
    )
    return any(phrase in text for phrase in phrases)


def _priority_from_urgency(urgency: int) -> Priority:
    try:
        value = int(urgency)
    except (TypeError, ValueError):
        value = int(Priority.NORMAL)

    if value >= int(Priority.SYSTEM_COMMAND):
        return Priority.SYSTEM_COMMAND
    if value >= int(Priority.URGENT):
        return Priority.URGENT
    if value >= int(Priority.USEFUL_ADVICE):
        return Priority.USEFUL_ADVICE
    if value <= int(Priority.IDLE_BANTER):
        return Priority.IDLE_BANTER
    return Priority.NORMAL


# ---------------------------------------------------------------------------
# Construction from config
# ---------------------------------------------------------------------------


def perception_settings_from_config(config: Any) -> PerceptionSettings:
    raw = getattr(config, "raw", {}) if hasattr(config, "raw") else {}
    perception = raw.get("perception", {}) if isinstance(raw, dict) else {}
    visual_cache = perception.get("visual_cache", {}) if isinstance(perception, dict) else {}
    fresh_policy = perception.get("fresh_vlm_policy", {}) if isinstance(perception, dict) else {}

    return PerceptionSettings(
        mode=str(perception.get("mode", "hybrid_cache_first")),
        universal_first=bool(perception.get("universal_first", True)),
        profile_enrichment=bool(perception.get("profile_enrichment", True)),
        caption_history_length=int(visual_cache.get("caption_history_length", 5)),
        max_caption_age_seconds=float(visual_cache.get("max_caption_age_seconds", 14.0)),
        fresh_enough_seconds=float(visual_cache.get("fresh_enough_seconds", 4.0)),
        call_fresh_vlm_when=[str(item) for item in fresh_policy.get("call_fresh_vlm_when", [])],
        skip_fresh_vlm_when=[str(item) for item in fresh_policy.get("skip_fresh_vlm_when", [])],
    )


def perception_manager_from_config(
    config: Any,
    vlm_client: VLMClient,
    screen_capture: Any,
    runtime_state: Any,
    profile_manager: Any,
    event_bus: Optional[object] = None,
    logger: Optional[object] = None,
) -> PerceptionManager:
    return PerceptionManager(
        settings=perception_settings_from_config(config),
        vlm_client=vlm_client,
        screen_capture=screen_capture,
        runtime_state=runtime_state,
        profile_manager=profile_manager,
        event_bus=event_bus,
        logger=logger,
    )


# ---------------------------------------------------------------------------
# Optional smoke test
# ---------------------------------------------------------------------------


if __name__ == "__main__":
    print("PerceptionManager smoke test requires RuntimeState, ScreenCapture, ProfileManager, and VLMClient.")
