"""
AI Commentator v3.0
core/events.py

Purpose:
    Define the universal event model used by the entire pipeline.

Why this exists:
    v3.0 is not a single linear script. It is a real-time system where screen
    capture, STT, perception, decision-making, LLM generation, and TTS can all
    happen at different speeds. Events give those modules a common language.

Core idea:
    The pipeline should move around typed events with priority, confidence,
    timestamps, and stale-after rules instead of passing loose strings and
    globals everywhere.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, Optional
from uuid import uuid4
import time


# ---------------------------------------------------------------------------
# Event categories
# ---------------------------------------------------------------------------


class EventType(str, Enum):
    """Universal event types understood by the v3.0 core pipeline."""

    # System lifecycle
    SYSTEM_STARTED = "system_started"
    SYSTEM_STOPPING = "system_stopping"
    SYSTEM_WARNING = "system_warning"
    SERVICE_STATUS = "service_status"

    # Screen/capture events
    FRAME_CAPTURED = "frame_captured"
    SCREEN_CHANGED = "screen_changed"

    # Speech/STT events
    SPEECH_STARTED = "speech_started"
    SPEECH_FINALIZED = "speech_finalized"
    WAKE_WORD_DETECTED = "wake_word_detected"
    USER_COMMAND_DETECTED = "user_command_detected"

    # Perception events
    VISUAL_STATE_REQUESTED = "visual_state_requested"
    VISUAL_STATE_UPDATED = "visual_state_updated"
    VISUAL_CACHE_USED = "visual_cache_used"
    VISUAL_CACHE_MISS = "visual_cache_miss"
    GAME_EVENT_DETECTED = "game_event_detected"
    PROFILE_DETECTED = "profile_detected"
    PROFILE_CHANGED = "profile_changed"

    # Decision/reply events
    USER_INTENT_DETECTED = "user_intent_detected"
    REPLY_REQUESTED = "reply_requested"
    REPLY_GENERATED = "reply_generated"
    REPLY_DROPPED = "reply_dropped"

    # Audio/TTS events
    TTS_REQUESTED = "tts_requested"
    TTS_STARTED = "tts_started"
    TTS_FINISHED = "tts_finished"
    TTS_INTERRUPTED = "tts_interrupted"
    TTS_FAILED = "tts_failed"


class Priority(int, Enum):
    """Event/reply priority scale."""

    IGNORE = 0
    IDLE_BANTER = 1
    NORMAL = 2
    USEFUL_ADVICE = 3
    URGENT = 4
    SYSTEM_COMMAND = 5


class Confidence(str, Enum):
    """Human-readable confidence bands for perception and decisions."""

    UNKNOWN = "unknown"
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CONFIRMED = "confirmed"


class ScreenMode(str, Enum):
    """Universal screen modes. Profiles may add more specific interpretation."""

    UNKNOWN = "unknown"
    DESKTOP = "desktop"
    LAUNCHER = "launcher"
    MAIN_MENU = "main_menu"
    LOBBY = "lobby"
    LOADING = "loading"
    ACTIVE_GAMEPLAY = "active_gameplay"
    PAUSE_MENU = "pause_menu"
    SETTINGS = "settings"
    INVENTORY_OR_SHOP = "inventory_or_shop"
    DIALOGUE_OR_CUTSCENE = "dialogue_or_cutscene"
    DEATH_OR_FAILURE = "death_or_failure"
    VICTORY_OR_SUCCESS = "victory_or_success"
    POST_GAME = "post_game"


class UniversalGameEvent(str, Enum):
    """Game-agnostic event categories used before profile-specific enrichment."""

    NONE = "none"
    PLAYER_SUCCESS = "player_success"
    PLAYER_FAILURE = "player_failure"
    PLAYER_DEATH = "player_death"
    DANGER_OR_DAMAGE = "danger_or_damage"
    LOW_RESOURCE = "low_resource"
    OBJECTIVE_PROGRESS = "objective_progress"
    NEW_ITEM_OR_REWARD = "new_item_or_reward"
    MENU_OR_INVENTORY_OPENED = "menu_or_inventory_opened"
    LOADING_OR_MATCHMAKING = "loading_or_matchmaking"
    DIALOGUE_OR_STORY = "dialogue_or_story"
    LEVEL_OR_AREA_TRANSITION = "level_or_area_transition"
    VICTORY = "victory"
    DEFEAT = "defeat"
    UNKNOWN_NOTABLE_CHANGE = "unknown_notable_change"


class UserIntent(str, Enum):
    """Universal user intent categories after STT cleanup."""

    CASUAL_COMMENT = "casual_comment"
    DIRECT_CHARACTER_ADDRESS = "direct_character_address"
    SCREEN_QUESTION = "screen_question"
    GAMEPLAY_ADVICE = "gameplay_advice"
    BUILD_OR_STRATEGY_ADVICE = "build_or_strategy_advice"
    SYSTEM_COMMAND = "system_command"
    CORRECTION = "correction"
    STOP_OR_MUTE = "stop_or_mute"
    UNKNOWN = "unknown"


# ---------------------------------------------------------------------------
# Base event object
# ---------------------------------------------------------------------------


@dataclass
class PipelineEvent:
    """
    A single event flowing through the pipeline.

    Every event has:
        - a unique id
        - an event type
        - a timestamp
        - a source module
        - priority
        - confidence
        - optional stale-after timeout
        - arbitrary payload
    """

    event_type: EventType
    source: str
    payload: Dict[str, Any] = field(default_factory=dict)
    priority: Priority = Priority.NORMAL
    confidence: Confidence | str = Confidence.UNKNOWN
    created_at: float = field(default_factory=time.time)
    stale_after_seconds: Optional[float] = None
    event_id: str = field(default_factory=lambda: uuid4().hex)
    parent_id: Optional[str] = None

    def age_seconds(self) -> float:
        return time.time() - self.created_at

    def is_stale(self, now: Optional[float] = None) -> bool:
        if self.stale_after_seconds is None:
            return False
        current = time.time() if now is None else now
        return (current - self.created_at) > self.stale_after_seconds

    def is_urgent(self) -> bool:
        return int(self.priority) >= int(Priority.URGENT)

    def child(
        self,
        event_type: EventType,
        source: str,
        payload: Optional[Dict[str, Any]] = None,
        priority: Optional[Priority] = None,
        confidence: Confidence | str | None = None,
        stale_after_seconds: Optional[float] = None,
    ) -> "PipelineEvent":
        """Create a child event linked back to this event."""
        return PipelineEvent(
            event_type=event_type,
            source=source,
            payload=payload or {},
            priority=priority if priority is not None else self.priority,
            confidence=confidence if confidence is not None else self.confidence,
            stale_after_seconds=stale_after_seconds,
            parent_id=self.event_id,
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "event_id": self.event_id,
            "parent_id": self.parent_id,
            "event_type": enum_value(self.event_type),
            "source": self.source,
            "priority": int(self.priority),
            "priority_name": self.priority.name,
            "confidence": enum_value(self.confidence),
            "created_at": self.created_at,
            "age_seconds": round(self.age_seconds(), 3),
            "stale_after_seconds": self.stale_after_seconds,
            "is_stale": self.is_stale(),
            "payload": json_safe(self.payload),
        }


# ---------------------------------------------------------------------------
# Convenience event constructors
# ---------------------------------------------------------------------------


def system_started(source: str = "main", **payload: Any) -> PipelineEvent:
    return PipelineEvent(
        event_type=EventType.SYSTEM_STARTED,
        source=source,
        payload=payload,
        priority=Priority.SYSTEM_COMMAND,
        confidence=Confidence.CONFIRMED,
    )


def system_warning(message: str, source: str = "system", **payload: Any) -> PipelineEvent:
    data = {"message": message, **payload}
    return PipelineEvent(
        event_type=EventType.SYSTEM_WARNING,
        source=source,
        payload=data,
        priority=Priority.SYSTEM_COMMAND,
        confidence=Confidence.CONFIRMED,
    )


def frame_captured(
    source: str,
    frame_id: str,
    width: int,
    height: int,
    monitor_index: int,
    **payload: Any,
) -> PipelineEvent:
    return PipelineEvent(
        event_type=EventType.FRAME_CAPTURED,
        source=source,
        payload={
            "frame_id": frame_id,
            "width": width,
            "height": height,
            "monitor_index": monitor_index,
            **payload,
        },
        priority=Priority.IGNORE,
        confidence=Confidence.CONFIRMED,
        stale_after_seconds=2.0,
    )


def speech_started(source: str = "stt", **payload: Any) -> PipelineEvent:
    return PipelineEvent(
        event_type=EventType.SPEECH_STARTED,
        source=source,
        payload=payload,
        priority=Priority.NORMAL,
        confidence=Confidence.MEDIUM,
        stale_after_seconds=8.0,
    )


def speech_finalized(
    text: str,
    source: str = "stt",
    corrected_text: Optional[str] = None,
    confidence: Confidence | str = Confidence.MEDIUM,
    **payload: Any,
) -> PipelineEvent:
    return PipelineEvent(
        event_type=EventType.SPEECH_FINALIZED,
        source=source,
        payload={
            "text": text,
            "corrected_text": corrected_text or text,
            **payload,
        },
        priority=Priority.NORMAL,
        confidence=confidence,
        stale_after_seconds=14.0,
    )


def wake_word_detected(
    wake_word: str,
    source: str = "stt",
    partial_text: str = "",
    **payload: Any,
) -> PipelineEvent:
    return PipelineEvent(
        event_type=EventType.WAKE_WORD_DETECTED,
        source=source,
        payload={
            "wake_word": wake_word,
            "partial_text": partial_text,
            **payload,
        },
        priority=Priority.USEFUL_ADVICE,
        confidence=Confidence.HIGH,
        stale_after_seconds=8.0,
    )


def visual_state_updated(
    source: str,
    visible_app_or_game: str = "unknown",
    screen_mode: ScreenMode | str = ScreenMode.UNKNOWN,
    short_caption: str = "",
    confidence: Confidence | str = Confidence.UNKNOWN,
    **payload: Any,
) -> PipelineEvent:
    return PipelineEvent(
        event_type=EventType.VISUAL_STATE_UPDATED,
        source=source,
        payload={
            "visible_app_or_game": visible_app_or_game,
            "screen_mode": enum_value(screen_mode),
            "short_caption": short_caption,
            **payload,
        },
        priority=Priority.NORMAL,
        confidence=confidence,
        stale_after_seconds=14.0,
    )


def game_event_detected(
    event_category: UniversalGameEvent | str,
    source: str,
    description: str = "",
    priority: Priority = Priority.USEFUL_ADVICE,
    confidence: Confidence | str = Confidence.MEDIUM,
    **payload: Any,
) -> PipelineEvent:
    return PipelineEvent(
        event_type=EventType.GAME_EVENT_DETECTED,
        source=source,
        payload={
            "event_category": enum_value(event_category),
            "description": description,
            **payload,
        },
        priority=priority,
        confidence=confidence,
        stale_after_seconds=6.0 if int(priority) >= int(Priority.URGENT) else 12.0,
    )


def user_intent_detected(
    intent: UserIntent | str,
    source: str = "intent",
    text: str = "",
    priority: Priority = Priority.NORMAL,
    confidence: Confidence | str = Confidence.MEDIUM,
    **payload: Any,
) -> PipelineEvent:
    return PipelineEvent(
        event_type=EventType.USER_INTENT_DETECTED,
        source=source,
        payload={
            "intent": enum_value(intent),
            "text": text,
            **payload,
        },
        priority=priority,
        confidence=confidence,
        stale_after_seconds=12.0,
    )


def reply_requested(
    source: str,
    reason: str,
    priority: Priority,
    prompt_context: Optional[Dict[str, Any]] = None,
    parent_id: Optional[str] = None,
    **payload: Any,
) -> PipelineEvent:
    return PipelineEvent(
        event_type=EventType.REPLY_REQUESTED,
        source=source,
        payload={
            "reason": reason,
            "prompt_context": prompt_context or {},
            **payload,
        },
        priority=priority,
        confidence=Confidence.CONFIRMED,
        stale_after_seconds=_reply_stale_seconds(priority),
        parent_id=parent_id,
    )


def reply_generated(
    text: str,
    source: str = "llm",
    priority: Priority = Priority.NORMAL,
    parent_id: Optional[str] = None,
    **payload: Any,
) -> PipelineEvent:
    return PipelineEvent(
        event_type=EventType.REPLY_GENERATED,
        source=source,
        payload={
            "text": text,
            **payload,
        },
        priority=priority,
        confidence=Confidence.CONFIRMED,
        stale_after_seconds=_reply_stale_seconds(priority),
        parent_id=parent_id,
    )


def tts_requested(
    text: str,
    source: str = "response_policy",
    priority: Priority = Priority.NORMAL,
    mode: str = "fast",
    parent_id: Optional[str] = None,
    **payload: Any,
) -> PipelineEvent:
    return PipelineEvent(
        event_type=EventType.TTS_REQUESTED,
        source=source,
        payload={
            "text": text,
            "mode": mode,
            **payload,
        },
        priority=priority,
        confidence=Confidence.CONFIRMED,
        stale_after_seconds=_reply_stale_seconds(priority),
        parent_id=parent_id,
    )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _reply_stale_seconds(priority: Priority) -> float:
    if priority == Priority.IDLE_BANTER:
        return 6.0
    if priority == Priority.NORMAL:
        return 10.0
    if priority == Priority.USEFUL_ADVICE:
        return 14.0
    if priority == Priority.URGENT:
        return 5.0
    if priority == Priority.SYSTEM_COMMAND:
        return 30.0
    return 4.0


def enum_value(value: Any) -> Any:
    if isinstance(value, Enum):
        return value.value
    return value


def json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [json_safe(item) for item in value]
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


# ---------------------------------------------------------------------------
# Optional smoke test
# ---------------------------------------------------------------------------


if __name__ == "__main__":
    event = speech_finalized("Jinx, what is happening on screen?")
    intent = user_intent_detected(
        UserIntent.SCREEN_QUESTION,
        text=event.payload["corrected_text"],
        priority=Priority.USEFUL_ADVICE,
    )
    reply = reply_requested(
        source="decision",
        reason="user_asked_screen_question",
        priority=Priority.USEFUL_ADVICE,
        parent_id=intent.event_id,
        prompt_context={"needs_fresh_vision": True},
    )

    print(event.to_dict())
    print(intent.to_dict())
    print(reply.to_dict())
