"""
AI Commentator v3.0
decision/decision_engine.py

Purpose:
    Decide when the assistant should respond and what kind of reply should be
    requested from the LLM.

Why this exists:
    STT tells us what the user said. Intent tells us what they meant. Perception
    tells us what is visible. Profiles tell us domain guidance. The decision
    engine combines those signals and decides whether to ask the LLM for a reply.

Design principle:
    The assistant should not speak just because something happened. It should
    speak when the response is timely, useful, direct, entertaining, or urgent.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Optional
import time

from core.events import (
    EventType,
    PipelineEvent,
    Priority,
    UserIntent,
    reply_requested,
)


@dataclass(frozen=True)
class DecisionSettings:
    """Settings controlling response decisions."""

    allow_silence: bool = True
    default_priority: Priority = Priority.NORMAL
    latest_reply_wins: bool = True
    drop_low_priority_when_tts_busy: bool = True
    interrupt_current_tts_at_or_above_priority: Priority = Priority.URGENT
    idle_banter_cooldown_seconds: float = 20.0
    normal_response_cooldown_seconds: float = 2.0
    urgent_reaction_cooldown_seconds: float = 1.0

    # Background VLM should update awareness; it should not force speech unless
    # the event is actually worth interrupting gameplay for.
    auto_react_to_game_events: bool = True
    auto_react_event_categories: tuple[str, ...] = (
        "player_success",
        "player_failure",
        "player_death",
        "danger_or_damage",
        "low_resource",
        "objective_progress",
        "victory",
        "defeat",
    )
    drop_game_event_categories: tuple[str, ...] = (
        "none",
        "loading_or_matchmaking",
        "menu_or_inventory_opened",
        "dialogue_or_story",
        "level_or_area_transition",
        "unknown_notable_change",
    )
    ignore_tooling_visual_events: bool = True
    game_event_reaction_cooldown_seconds: float = 12.0


@dataclass(frozen=True)
class ResponseDecision:
    """Result of deciding whether to request a reply."""

    should_request_reply: bool
    reason: str
    priority: Priority = Priority.NORMAL
    response_mode: str = "normal"
    needs_fresh_vision: bool = False
    needs_profile_knowledge: bool = False
    allow_banter: bool = True
    max_sentences: int = 2
    prompt_context: Dict[str, Any] = field(default_factory=dict)
    drop_reason: str = ""


class DecisionEngine:
    """
    Event-driven response decision layer.

    It listens to intent, perception, and game-event events, then publishes
    REPLY_REQUESTED when the character should answer or react.
    """

    def __init__(
        self,
        settings: DecisionSettings,
        runtime_state: Any,
        profile_manager: Any,
        event_bus: Optional[object] = None,
        logger: Optional[object] = None,
    ) -> None:
        self.settings = settings
        self.runtime_state = runtime_state
        self.profile_manager = profile_manager
        self.event_bus = event_bus
        self.logger = logger

        self.decisions_made = 0
        self.replies_requested = 0
        self.replies_dropped = 0
        self.last_idle_banter_at = 0.0
        self.last_normal_response_at = 0.0
        self.last_urgent_reaction_at = 0.0
        self.last_game_event_reaction_at = 0.0

        # Intent may arrive before a fresh VLM call completes. If the intent needs
        # vision and cache is stale, store a pending decision until visual state
        # updates or cache-used confirms no fresh call is coming.
        self.pending_intent_event: Optional[PipelineEvent] = None

    # ------------------------------------------------------------------
    # Event bus integration
    # ------------------------------------------------------------------

    def subscribe_to_bus(self, bus: Any) -> None:
        self.event_bus = bus
        bus.subscribe(
            "decision_engine",
            (
                EventType.USER_INTENT_DETECTED,
                EventType.VISUAL_CACHE_USED,
                EventType.VISUAL_STATE_UPDATED,
                EventType.GAME_EVENT_DETECTED,
            ),
            self.handle_event,
            include_stale=False,
        )

    def handle_event(self, event: PipelineEvent) -> None:
        if event.event_type == EventType.USER_INTENT_DETECTED:
            self._handle_intent(event)
            return

        if event.event_type == EventType.VISUAL_CACHE_USED:
            if self.pending_intent_event is not None:
                pending = self.pending_intent_event
                self.pending_intent_event = None
                self._decide_and_publish(pending, trigger="visual_cache_used")
            return

        if event.event_type == EventType.VISUAL_STATE_UPDATED:
            if self.pending_intent_event is not None:
                pending = self.pending_intent_event
                self.pending_intent_event = None
                self._decide_and_publish(pending, trigger="visual_state_updated_after_pending_intent")
            return

        if event.event_type == EventType.GAME_EVENT_DETECTED:
            self._decide_and_publish(event, trigger="game_event")
            return

    # ------------------------------------------------------------------
    # Intent handling
    # ------------------------------------------------------------------

    def _handle_intent(self, event: PipelineEvent) -> None:
        context = self._context_with_event(event)
        intent = str(event.payload.get("intent", UserIntent.UNKNOWN.value))
        needs_fresh_vision = bool(event.payload.get("needs_fresh_vision", False))
        visual_is_fresh = bool(context.get("visual_is_fresh", False))

        if intent == UserIntent.STOP_OR_MUTE.value:
            # TTS manager will eventually handle the actual mute/stop command.
            # No character reply should be generated.
            self._drop(event, reason="stop_or_mute_command_no_llm_reply")
            return

        if needs_fresh_vision and not visual_is_fresh:
            self.pending_intent_event = event
            self._log_info(
                "DECISION",
                "Intent waiting for fresh visual context",
                intent=intent,
                event_id=event.event_id,
            )
            return

        self._decide_and_publish(event, trigger="intent")

    # ------------------------------------------------------------------
    # Core decision logic
    # ------------------------------------------------------------------

    def decide(self, event: PipelineEvent, trigger: str = "unknown") -> ResponseDecision:
        context = self._context_with_event(event)
        profile_guidance = self._profile_guidance(context)

        intent = str(context.get("last_user_intent", "unknown"))
        tts_is_speaking = bool(context.get("tts_is_speaking", False))
        event_priority = event.priority if isinstance(event.priority, Priority) else Priority.NORMAL

        base_priority = max_priority(event_priority, getattr(profile_guidance, "priority", self.settings.default_priority))
        response_mode = str(getattr(profile_guidance, "response_mode", "normal"))
        should_respond = bool(getattr(profile_guidance, "should_respond", True))
        reason = str(getattr(profile_guidance, "reason", "profile_guidance"))

        if event.event_type == EventType.GAME_EVENT_DETECTED:
            auto_react_ok, auto_react_reason = self._should_auto_react_to_game_event(event, context)
            if not auto_react_ok:
                return ResponseDecision(
                    should_request_reply=False,
                    reason="game_event_detected",
                    priority=base_priority,
                    response_mode="reaction",
                    prompt_context=context,
                    drop_reason=auto_react_reason,
                )

            base_priority = max_priority(base_priority, event.priority)
            response_mode = "reaction"
            should_respond = True
            reason = "game_event_detected"

        if intent == UserIntent.DIRECT_CHARACTER_ADDRESS.value:
            base_priority = max_priority(base_priority, Priority.USEFUL_ADVICE)
            should_respond = True
            reason = "direct_character_address"

        if intent in (
            UserIntent.SCREEN_QUESTION.value,
            UserIntent.GAMEPLAY_ADVICE.value,
            UserIntent.BUILD_OR_STRATEGY_ADVICE.value,
        ):
            base_priority = max_priority(base_priority, Priority.USEFUL_ADVICE)
            should_respond = True
            response_mode = "advice"
            reason = "user_requested_help_or_visual_answer"

        if not should_respond and self.settings.allow_silence:
            return ResponseDecision(
                should_request_reply=False,
                reason=reason,
                priority=base_priority,
                response_mode=response_mode,
                prompt_context=context,
                drop_reason="profile_or_policy_allows_silence",
            )

        cooldown_drop = self._cooldown_drop_reason(base_priority)
        if cooldown_drop:
            return ResponseDecision(
                should_request_reply=False,
                reason=reason,
                priority=base_priority,
                response_mode=response_mode,
                prompt_context=context,
                drop_reason=cooldown_drop,
            )

        if tts_is_speaking and self.settings.drop_low_priority_when_tts_busy:
            current_priority = int(context.get("tts_current_priority", int(Priority.NORMAL)))
            if int(base_priority) < int(Priority.USEFUL_ADVICE) and current_priority >= int(base_priority):
                return ResponseDecision(
                    should_request_reply=False,
                    reason=reason,
                    priority=base_priority,
                    response_mode=response_mode,
                    prompt_context=context,
                    drop_reason="tts_busy_low_priority_response",
                )

        return ResponseDecision(
            should_request_reply=True,
            reason=reason,
            priority=base_priority,
            response_mode=response_mode,
            needs_fresh_vision=bool(getattr(profile_guidance, "needs_fresh_vision", False)),
            needs_profile_knowledge=bool(getattr(profile_guidance, "needs_profile_knowledge", False)),
            allow_banter=bool(getattr(profile_guidance, "allow_banter", True)),
            max_sentences=int(getattr(profile_guidance, "max_sentences", 2)),
            prompt_context=context,
        )

    def _decide_and_publish(self, event: PipelineEvent, trigger: str) -> None:
        decision = self.decide(event, trigger=trigger)
        self.decisions_made += 1

        self._log_info(
            "DECISION",
            "Decision made",
            trigger=trigger,
            event_type=event.event_type.value,
            should_request_reply=decision.should_request_reply,
            priority=int(decision.priority),
            response_mode=decision.response_mode,
            reason=decision.reason,
            drop_reason=decision.drop_reason,
        )

        if not decision.should_request_reply:
            self._drop(event, reason=decision.drop_reason or decision.reason)
            return

        request = reply_requested(
            source="decision_engine",
            reason=decision.reason,
            priority=decision.priority,
            prompt_context={
                **decision.prompt_context,
                "response_mode": decision.response_mode,
                "needs_profile_knowledge": decision.needs_profile_knowledge,
                "allow_banter": decision.allow_banter,
                "max_sentences": decision.max_sentences,
                "decision_trigger": trigger,
            },
            parent_id=event.event_id,
        )

        self.replies_requested += 1
        self._mark_cooldown(decision.priority)
        self._publish(request)

    def _drop(self, event: PipelineEvent, reason: str) -> None:
        self.replies_dropped += 1
        if self.logger is not None and hasattr(self.logger, "dropped_reply"):
            self.logger.dropped_reply(
                reason=reason,
                event_type=event.event_type.value,
                event_id=event.event_id,
                priority=int(event.priority),
            )

        drop_event = event.child(
            EventType.REPLY_DROPPED,
            source="decision_engine",
            payload={"reason": reason},
            priority=event.priority,
            stale_after_seconds=5.0,
        )
        self._publish(drop_event)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _context_with_event(self, event: PipelineEvent) -> Dict[str, Any]:
        context = self._safe_prompt_context()
        context.update(
            {
                "trigger_event_type": event.event_type.value,
                "trigger_event_id": event.event_id,
                "trigger_payload": event.payload,
                "trigger_priority": int(event.priority),
            }
        )

        if event.event_type == EventType.USER_INTENT_DETECTED:
            context["last_user_intent"] = str(event.payload.get("intent", context.get("last_user_intent", "unknown")))
            context["last_user_text"] = str(event.payload.get("text", context.get("last_user_text", "")))
            context["needs_fresh_vision"] = bool(event.payload.get("needs_fresh_vision", False))
            context["needs_profile_knowledge"] = bool(event.payload.get("needs_profile_knowledge", False))

        if event.event_type == EventType.GAME_EVENT_DETECTED:
            context["notable_event"] = str(event.payload.get("event_category", context.get("notable_event", "none")))
            context["game_event_description"] = str(event.payload.get("description", ""))

        return context

    def _safe_prompt_context(self) -> Dict[str, Any]:
        if self.runtime_state is not None and hasattr(self.runtime_state, "prompt_context"):
            try:
                return dict(self.runtime_state.prompt_context())
            except Exception as error:  # noqa: BLE001
                self._log_exception("DECISION", "Failed to read runtime context", error)
        return {}

    def _profile_guidance(self, context: Dict[str, Any]) -> Any:
        if self.profile_manager is not None and hasattr(self.profile_manager, "response_guidance"):
            try:
                return self.profile_manager.response_guidance(context)
            except Exception as error:  # noqa: BLE001
                self._log_exception("DECISION", "Profile response guidance failed", error)
        return _FallbackGuidance()

    def _should_auto_react_to_game_event(self, event: PipelineEvent, context: Dict[str, Any]) -> tuple[bool, str]:
        if not self.settings.auto_react_to_game_events:
            return False, "auto_game_event_reactions_disabled"

        category = _event_category(event, context)
        if not category:
            category = "none"

        if self.settings.ignore_tooling_visual_events and _looks_like_tooling_event(event, context):
            return False, "tooling_or_terminal_visual_event"

        if category in self.settings.drop_game_event_categories:
            return False, f"game_event_category_suppressed:{category}"

        if category not in self.settings.auto_react_event_categories:
            return False, f"game_event_category_not_autoreact:{category}"

        now = time.time()
        if now - self.last_game_event_reaction_at < self.settings.game_event_reaction_cooldown_seconds:
            return False, "game_event_reaction_cooldown"

        self.last_game_event_reaction_at = now
        return True, "game_event_allowed"

    def _cooldown_drop_reason(self, priority: Priority) -> str:
        now = time.time()
        if priority == Priority.IDLE_BANTER:
            if now - self.last_idle_banter_at < self.settings.idle_banter_cooldown_seconds:
                return "idle_banter_cooldown"
        elif priority == Priority.NORMAL:
            if now - self.last_normal_response_at < self.settings.normal_response_cooldown_seconds:
                return "normal_response_cooldown"
        elif priority >= Priority.URGENT:
            if now - self.last_urgent_reaction_at < self.settings.urgent_reaction_cooldown_seconds:
                return "urgent_reaction_cooldown"
        return ""

    def _mark_cooldown(self, priority: Priority) -> None:
        now = time.time()
        if priority == Priority.IDLE_BANTER:
            self.last_idle_banter_at = now
        elif priority == Priority.NORMAL:
            self.last_normal_response_at = now
        elif priority >= Priority.URGENT:
            self.last_urgent_reaction_at = now

    def stats(self) -> Dict[str, Any]:
        return {
            "decisions_made": self.decisions_made,
            "replies_requested": self.replies_requested,
            "replies_dropped": self.replies_dropped,
            "has_pending_intent": self.pending_intent_event is not None,
        }

    def _publish(self, event: PipelineEvent) -> None:
        if self.event_bus is not None and hasattr(self.event_bus, "publish"):
            self.event_bus.publish(event)

    def _log_info(self, component: str, message: str, **fields: Any) -> None:
        if self.logger is not None and hasattr(self.logger, "info"):
            self.logger.info(component, message, **fields)

    def _log_exception(self, component: str, message: str, error: BaseException, **fields: Any) -> None:
        if self.logger is not None and hasattr(self.logger, "exception"):
            self.logger.exception(component, message, error, **fields)
        elif self.logger is not None and hasattr(self.logger, "error"):
            self.logger.error(component, f"{message}: {error}", **fields)


@dataclass(frozen=True)
class _FallbackGuidance:
    should_respond: bool = True
    priority: Priority = Priority.NORMAL
    response_mode: str = "normal"
    needs_fresh_vision: bool = False
    needs_profile_knowledge: bool = False
    allow_banter: bool = True
    max_sentences: int = 2
    reason: str = "fallback_guidance"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def max_priority(a: Priority, b: Priority) -> Priority:
    return a if int(a) >= int(b) else b


def _priority_from_config_value(value: Any, default: Priority) -> Priority:
    if isinstance(value, Priority):
        return value
    try:
        return Priority(int(value))
    except Exception:
        text = str(value).strip().upper()
        return Priority.__members__.get(text, default)



def _event_category(event: PipelineEvent, context: Dict[str, Any]) -> str:
    payload = event.payload if isinstance(event.payload, dict) else {}
    category = (
        payload.get("event_category")
        or payload.get("notable_event")
        or context.get("notable_event")
        or "none"
    )
    return str(category or "none").strip().lower()


def _looks_like_tooling_event(event: PipelineEvent, context: Dict[str, Any]) -> bool:
    text_parts = []

    def collect(value: Any) -> None:
        if isinstance(value, dict):
            for item in value.values():
                collect(item)
        elif isinstance(value, (list, tuple)):
            for item in value:
                collect(item)
        elif value is not None:
            text_parts.append(str(value))

    collect(event.payload)
    collect(context.get("visible_text"))
    collect(context.get("short_caption"))
    collect(context.get("game_event_description"))
    collect(context.get("visual_context"))

    haystack = " ".join(text_parts).lower()
    tooling_terms = (
        "ai commentator",
        "[start]",
        "launching ai commentator",
        "requirement already satisfied",
        "pip",
        ".venv",
        "traceback",
        "exception",
        "koboldcpp",
        "ollama",
        "powershell",
        "cmd.exe",
        "windows terminal",
        "session_",
        "metrics",
        "logs",
        "python",
    )
    return any(term in haystack for term in tooling_terms)


# ---------------------------------------------------------------------------
# Construction from config
# ---------------------------------------------------------------------------


def decision_settings_from_config(config: Any) -> DecisionSettings:
    raw = getattr(config, "raw", {}) if hasattr(config, "raw") else {}
    policy = raw.get("response_policy", {}) if isinstance(raw, dict) else {}
    cooldowns = policy.get("cooldowns", {}) if isinstance(policy, dict) else {}
    game_events = policy.get("game_event_reactions", {}) if isinstance(policy, dict) else {}

    return DecisionSettings(
        allow_silence=bool(policy.get("allow_silence", True)),
        default_priority=_priority_from_config_value(policy.get("default_priority", int(Priority.NORMAL)), Priority.NORMAL),
        latest_reply_wins=bool(policy.get("latest_reply_wins", True)),
        drop_low_priority_when_tts_busy=bool(policy.get("drop_low_priority_when_tts_busy", True)),
        interrupt_current_tts_at_or_above_priority=_priority_from_config_value(
            policy.get("interrupt_current_tts_at_or_above_priority", int(Priority.URGENT)),
            Priority.URGENT,
        ),
        idle_banter_cooldown_seconds=float(cooldowns.get("idle_banter_seconds", 20)),
        normal_response_cooldown_seconds=float(cooldowns.get("normal_response_seconds", 2)),
        urgent_reaction_cooldown_seconds=float(cooldowns.get("urgent_reaction_seconds", 1)),
        auto_react_to_game_events=bool(game_events.get("enabled", True)),
        auto_react_event_categories=tuple(str(item) for item in game_events.get(
            "auto_react_categories",
            [
                "player_success",
                "player_failure",
                "player_death",
                "danger_or_damage",
                "low_resource",
                "objective_progress",
                "victory",
                "defeat",
            ],
        )),
        drop_game_event_categories=tuple(str(item) for item in game_events.get(
            "drop_categories",
            [
                "none",
                "loading_or_matchmaking",
                "menu_or_inventory_opened",
                "dialogue_or_story",
                "level_or_area_transition",
                "unknown_notable_change",
            ],
        )),
        ignore_tooling_visual_events=bool(game_events.get("ignore_tooling_visual_events", True)),
        game_event_reaction_cooldown_seconds=float(game_events.get("cooldown_seconds", 12.0)),
    )


def decision_engine_from_config(
    config: Any,
    runtime_state: Any,
    profile_manager: Any,
    event_bus: Optional[object] = None,
    logger: Optional[object] = None,
) -> DecisionEngine:
    return DecisionEngine(
        settings=decision_settings_from_config(config),
        runtime_state=runtime_state,
        profile_manager=profile_manager,
        event_bus=event_bus,
        logger=logger,
    )


# ---------------------------------------------------------------------------
# Optional smoke test
# ---------------------------------------------------------------------------


if __name__ == "__main__":
    print("DecisionEngine smoke test requires RuntimeState, ProfileManager, and EventBus.")
