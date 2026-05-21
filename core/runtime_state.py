"""
AI Commentator v3.0
core/runtime_state.py

Purpose:
    Maintain the current shared state of the live pipeline.

Why this exists:
    Events are great for movement, but the pipeline also needs memory of the
    current situation: latest speech, latest visual state, current profile,
    recent game events, whether TTS is speaking, and whether cached vision is
    fresh enough to reuse.

Design principle:
    RuntimeState is the pipeline's short-term working memory. It should store
    compact state, not giant model prompts or long transcripts.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from threading import RLock
from typing import Any, Deque, Dict, List, Optional
import time

from core.events import (
    EventType,
    PipelineEvent,
    Priority,
    ScreenMode,
    UniversalGameEvent,
    enum_value,
    json_safe,
)


@dataclass
class VisualState:
    """Latest known visual understanding of the screen."""

    visible_app_or_game: str = "unknown"
    screen_mode: str = ScreenMode.UNKNOWN.value
    activity: str = ""
    visible_text: List[str] = field(default_factory=list)
    player_state: str = "unknown"
    notable_event: str = UniversalGameEvent.NONE.value
    urgency: int = int(Priority.NORMAL)
    confidence: str = "unknown"
    short_caption: str = ""
    profile_fields: Dict[str, Any] = field(default_factory=dict)
    raw: Dict[str, Any] = field(default_factory=dict)
    parse_warnings: List[str] = field(default_factory=list)
    request_reason: str = ""
    frame_id: str = ""
    vlm_duration_seconds: float = 0.0
    source: str = "none"
    updated_at: float = 0.0
    event_id: Optional[str] = None

    def age_seconds(self) -> float:
        if self.updated_at <= 0:
            return float("inf")
        return time.time() - self.updated_at

    def is_fresh(self, max_age_seconds: float) -> bool:
        return self.age_seconds() <= max_age_seconds

    def to_dict(self) -> Dict[str, Any]:
        return {
            "visible_app_or_game": self.visible_app_or_game,
            "screen_mode": self.screen_mode,
            "activity": self.activity,
            "visible_text": list(self.visible_text),
            "player_state": self.player_state,
            "notable_event": self.notable_event,
            "urgency": self.urgency,
            "confidence": self.confidence,
            "short_caption": self.short_caption,
            "profile_fields": json_safe(self.profile_fields),
            "raw": json_safe(self.raw),
            "parse_warnings": list(self.parse_warnings),
            "request_reason": self.request_reason,
            "frame_id": self.frame_id,
            "vlm_duration_seconds": self.vlm_duration_seconds,
            "source": self.source,
            "updated_at": self.updated_at,
            "age_seconds": round(self.age_seconds(), 3),
            "event_id": self.event_id,
        }


@dataclass
class SpeechState:
    """Latest known speech/STT state."""

    is_recording: bool = False
    last_raw_text: str = ""
    last_corrected_text: str = ""
    last_intent: str = "unknown"
    last_wake_word: str = ""
    last_speech_at: float = 0.0
    last_intent_at: float = 0.0
    event_id: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "is_recording": self.is_recording,
            "last_raw_text": self.last_raw_text,
            "last_corrected_text": self.last_corrected_text,
            "last_intent": self.last_intent,
            "last_wake_word": self.last_wake_word,
            "last_speech_at": self.last_speech_at,
            "last_intent_at": self.last_intent_at,
            "event_id": self.event_id,
        }


@dataclass
class TTSState:
    """Current TTS playback/generation state."""

    is_speaking: bool = False
    current_text: str = ""
    current_mode: str = "fast"
    current_priority: int = int(Priority.NORMAL)
    started_at: float = 0.0
    finished_at: float = 0.0
    last_error: str = ""
    event_id: Optional[str] = None

    def speaking_age_seconds(self) -> float:
        if not self.is_speaking or self.started_at <= 0:
            return 0.0
        return time.time() - self.started_at

    def to_dict(self) -> Dict[str, Any]:
        return {
            "is_speaking": self.is_speaking,
            "current_text": self.current_text,
            "current_mode": self.current_mode,
            "current_priority": self.current_priority,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "speaking_age_seconds": round(self.speaking_age_seconds(), 3),
            "last_error": self.last_error,
            "event_id": self.event_id,
        }


@dataclass
class FrameState:
    """Metadata about the latest captured frame."""

    frame_id: str = ""
    width: int = 0
    height: int = 0
    monitor_index: int = 0
    captured_at: float = 0.0
    source: str = "none"

    def age_seconds(self) -> float:
        if self.captured_at <= 0:
            return float("inf")
        return time.time() - self.captured_at

    def to_dict(self) -> Dict[str, Any]:
        return {
            "frame_id": self.frame_id,
            "width": self.width,
            "height": self.height,
            "monitor_index": self.monitor_index,
            "captured_at": self.captured_at,
            "age_seconds": round(self.age_seconds(), 3),
            "source": self.source,
        }


class RuntimeState:
    """
    Thread-safe short-term state store for the pipeline.

    RuntimeState should subscribe to important events and keep a compact snapshot
    available to perception, decision, LLM, and TTS modules.
    """

    def __init__(
        self,
        active_profile: str = "generic",
        fallback_profile: str = "generic",
        active_character: str = "",
        visual_cache_fresh_seconds: float = 4.0,
        max_recent_events: int = 40,
        max_recent_speech: int = 12,
        max_recent_replies: int = 12,
    ) -> None:
        self._lock = RLock()

        self.active_profile = active_profile
        self.fallback_profile = fallback_profile
        self.active_character = active_character
        self.visual_cache_fresh_seconds = visual_cache_fresh_seconds

        self.frame = FrameState()
        self.visual = VisualState()
        self.speech = SpeechState()
        self.tts = TTSState()

        self.recent_events: Deque[Dict[str, Any]] = deque(maxlen=max_recent_events)
        self.recent_speech: Deque[Dict[str, Any]] = deque(maxlen=max_recent_speech)
        self.recent_replies: Deque[Dict[str, Any]] = deque(maxlen=max_recent_replies)
        self.recent_game_events: Deque[Dict[str, Any]] = deque(maxlen=max_recent_events)

        self.started_at = time.time()
        self.last_updated_at = self.started_at
        self.is_running = False
        self.system_warnings: Deque[Dict[str, Any]] = deque(maxlen=20)

    # ------------------------------------------------------------------
    # Event bus integration
    # ------------------------------------------------------------------

    def subscribe_to_bus(self, bus: Any) -> None:
        """Subscribe this state object to the event bus."""

        bus.subscribe(
            "runtime_state_core",
            (
                EventType.SYSTEM_STARTED,
                EventType.SYSTEM_STOPPING,
                EventType.SYSTEM_WARNING,
                EventType.FRAME_CAPTURED,
                EventType.SPEECH_STARTED,
                EventType.SPEECH_FINALIZED,
                EventType.WAKE_WORD_DETECTED,
                EventType.USER_INTENT_DETECTED,
                EventType.VISUAL_STATE_UPDATED,
                EventType.GAME_EVENT_DETECTED,
                EventType.PROFILE_DETECTED,
                EventType.PROFILE_CHANGED,
                EventType.REPLY_GENERATED,
                EventType.REPLY_DROPPED,
                EventType.TTS_REQUESTED,
                EventType.TTS_STARTED,
                EventType.TTS_FINISHED,
                EventType.TTS_INTERRUPTED,
                EventType.TTS_FAILED,
            ),
            self.handle_event,
            include_stale=True,
        )

    def handle_event(self, event: PipelineEvent) -> None:
        """Update runtime state from a PipelineEvent."""

        with self._lock:
            self.last_updated_at = time.time()
            self._remember_event(event)

            if event.event_type == EventType.SYSTEM_STARTED:
                self.is_running = True

            elif event.event_type == EventType.SYSTEM_STOPPING:
                self.is_running = False

            elif event.event_type == EventType.SYSTEM_WARNING:
                self.system_warnings.append(event.to_dict())

            elif event.event_type == EventType.FRAME_CAPTURED:
                self._update_frame(event)

            elif event.event_type == EventType.SPEECH_STARTED:
                self.speech.is_recording = True
                self.speech.event_id = event.event_id

            elif event.event_type == EventType.SPEECH_FINALIZED:
                self._update_speech_finalized(event)

            elif event.event_type == EventType.WAKE_WORD_DETECTED:
                self.speech.last_wake_word = str(event.payload.get("wake_word", ""))
                self.speech.event_id = event.event_id

            elif event.event_type == EventType.USER_INTENT_DETECTED:
                self.speech.last_intent = str(event.payload.get("intent", "unknown"))
                self.speech.last_intent_at = event.created_at
                self.speech.event_id = event.event_id

            elif event.event_type == EventType.VISUAL_STATE_UPDATED:
                self._update_visual(event)

            elif event.event_type == EventType.GAME_EVENT_DETECTED:
                self.recent_game_events.append(event.to_dict())

            elif event.event_type == EventType.PROFILE_DETECTED:
                detected = str(event.payload.get("profile", "")).strip()
                if detected:
                    self.active_profile = detected

            elif event.event_type == EventType.PROFILE_CHANGED:
                profile = str(event.payload.get("profile", event.payload.get("new_profile", ""))).strip()
                if profile:
                    self.active_profile = profile

            elif event.event_type == EventType.REPLY_GENERATED:
                self.recent_replies.append(event.to_dict())

            elif event.event_type == EventType.REPLY_DROPPED:
                self.recent_replies.append(event.to_dict())

            elif event.event_type == EventType.TTS_REQUESTED:
                # Request does not mean speaking yet, but it records pending intent.
                self.tts.current_text = str(event.payload.get("text", ""))
                self.tts.current_mode = str(event.payload.get("mode", self.tts.current_mode))
                self.tts.current_priority = int(event.priority)
                self.tts.event_id = event.event_id

            elif event.event_type == EventType.TTS_STARTED:
                self.tts.is_speaking = True
                self.tts.started_at = event.created_at
                self.tts.finished_at = 0.0
                self.tts.current_text = str(event.payload.get("text", self.tts.current_text))
                self.tts.current_mode = str(event.payload.get("mode", self.tts.current_mode))
                self.tts.current_priority = int(event.priority)
                self.tts.last_error = ""
                self.tts.event_id = event.event_id

            elif event.event_type in (EventType.TTS_FINISHED, EventType.TTS_INTERRUPTED):
                self.tts.is_speaking = False
                self.tts.finished_at = event.created_at
                self.tts.event_id = event.event_id

            elif event.event_type == EventType.TTS_FAILED:
                self.tts.is_speaking = False
                self.tts.finished_at = event.created_at
                self.tts.last_error = str(event.payload.get("error", event.payload.get("message", "unknown error")))
                self.tts.event_id = event.event_id

    # ------------------------------------------------------------------
    # Snapshot API
    # ------------------------------------------------------------------

    def snapshot(self) -> Dict[str, Any]:
        """Return a JSON-safe snapshot of the current runtime state."""

        with self._lock:
            return {
                "active_profile": self.active_profile,
                "fallback_profile": self.fallback_profile,
                "active_character": self.active_character,
                "is_running": self.is_running,
                "uptime_seconds": round(time.time() - self.started_at, 3),
                "last_updated_at": self.last_updated_at,
                "frame": self.frame.to_dict(),
                "visual": self.visual.to_dict(),
                "speech": self.speech.to_dict(),
                "tts": self.tts.to_dict(),
                "recent_events": list(self.recent_events),
                "recent_speech": list(self.recent_speech),
                "recent_replies": list(self.recent_replies),
                "recent_game_events": list(self.recent_game_events),
                "system_warnings": list(self.system_warnings),
            }

    def prompt_context(self) -> Dict[str, Any]:
        """
        Return compact context suitable for decision-making or LLM prompting.

        This intentionally excludes noisy full event history unless another module
        explicitly needs it.
        """

        with self._lock:
            visual_age = round(self.visual.age_seconds(), 3)
            visual_is_fresh = self.visual_cache_is_fresh()
            visual_context = self.visual.to_dict()
            visual_context["visual_is_fresh"] = visual_is_fresh
            visual_context["visual_age_seconds"] = visual_age
            visual_context["is_current"] = visual_is_fresh

            return {
                "active_profile": self.active_profile,
                "active_character": self.active_character,
                "screen_mode": self.visual.screen_mode,
                "visible_app_or_game": self.visual.visible_app_or_game,
                "visual_caption": self.visual.short_caption,
                "visual_confidence": self.visual.confidence,
                "visual_age_seconds": visual_age,
                "visual_is_fresh": visual_is_fresh,
                "visual_context": visual_context,
                "latest_visual_state": visual_context,
                "profile_fields": json_safe(self.visual.profile_fields),
                "raw_visual": json_safe(self.visual.raw),
                "visual_parse_warnings": list(self.visual.parse_warnings),
                "player_state": self.visual.player_state,
                "notable_event": self.visual.notable_event,
                "recent_game_events": list(self.recent_game_events)[-5:],
                "last_user_text": self.speech.last_corrected_text,
                "last_user_intent": self.speech.last_intent,
                "tts_is_speaking": self.tts.is_speaking,
                "tts_current_priority": self.tts.current_priority,
            }

    def visual_cache_is_fresh(self, max_age_seconds: Optional[float] = None) -> bool:
        max_age = self.visual_cache_fresh_seconds if max_age_seconds is None else max_age_seconds
        return self.visual.is_fresh(max_age)

    def latest_user_text(self) -> str:
        with self._lock:
            return self.speech.last_corrected_text

    def current_screen_mode(self) -> str:
        with self._lock:
            return self.visual.screen_mode

    def tts_is_busy(self) -> bool:
        with self._lock:
            return self.tts.is_speaking

    # ------------------------------------------------------------------
    # Internal update helpers
    # ------------------------------------------------------------------

    def _remember_event(self, event: PipelineEvent) -> None:
        compact = event.to_dict()
        compact_payload = compact.get("payload", {})

        # Keep the recent_events list useful and compact. Large payloads, future
        # image bytes, or long text should not live here.
        if isinstance(compact_payload, dict):
            for key in list(compact_payload.keys()):
                value = compact_payload[key]
                if isinstance(value, str) and len(value) > 500:
                    compact_payload[key] = value[:500] + "..."

        self.recent_events.append(compact)

    def _update_frame(self, event: PipelineEvent) -> None:
        payload = event.payload
        self.frame = FrameState(
            frame_id=str(payload.get("frame_id", "")),
            width=int(payload.get("width", 0) or 0),
            height=int(payload.get("height", 0) or 0),
            monitor_index=int(payload.get("monitor_index", 0) or 0),
            captured_at=event.created_at,
            source=event.source,
        )

    def _update_speech_finalized(self, event: PipelineEvent) -> None:
        self.speech.is_recording = False
        self.speech.last_raw_text = str(event.payload.get("text", ""))
        self.speech.last_corrected_text = str(event.payload.get("corrected_text", self.speech.last_raw_text))
        self.speech.last_speech_at = event.created_at
        self.speech.event_id = event.event_id
        self.recent_speech.append(event.to_dict())

    def _update_visual(self, event: PipelineEvent) -> None:
        payload = event.payload

        visible_text = payload.get("visible_text", [])
        if isinstance(visible_text, str):
            visible_text_list = [visible_text]
        elif isinstance(visible_text, list):
            visible_text_list = [str(item) for item in visible_text]
        else:
            visible_text_list = []

        known_keys = {
            "visible_app_or_game",
            "screen_mode",
            "activity",
            "visible_text",
            "player_state",
            "notable_event",
            "urgency",
            "confidence",
            "short_caption",
            "profile_fields",
            "raw",
            "parse_warnings",
            "request_reason",
            "frame_id",
            "vlm_duration_seconds",
        }

        explicit_profile_fields = payload.get("profile_fields", {})
        if not isinstance(explicit_profile_fields, dict):
            explicit_profile_fields = {}

        extra_fields = {key: value for key, value in payload.items() if key not in known_keys}
        profile_fields = {**explicit_profile_fields, **extra_fields}

        confidence = str(payload.get("confidence", enum_value(event.confidence)) or enum_value(event.confidence))
        parse_warnings = payload.get("parse_warnings", [])
        if isinstance(parse_warnings, str):
            parse_warnings = [parse_warnings]
        elif not isinstance(parse_warnings, list):
            parse_warnings = []

        raw_visual = payload.get("raw", {})
        if not isinstance(raw_visual, dict):
            raw_visual = {"raw": raw_visual}

        self.visual = VisualState(
            visible_app_or_game=str(payload.get("visible_app_or_game", "unknown")),
            screen_mode=str(payload.get("screen_mode", ScreenMode.UNKNOWN.value)),
            activity=str(payload.get("activity", "")),
            visible_text=visible_text_list,
            player_state=str(payload.get("player_state", "unknown")),
            notable_event=str(payload.get("notable_event", UniversalGameEvent.NONE.value)),
            urgency=int(payload.get("urgency", int(event.priority)) or int(event.priority)),
            confidence=confidence,
            short_caption=str(payload.get("short_caption", "")),
            profile_fields=profile_fields,
            raw=raw_visual,
            parse_warnings=[str(item) for item in parse_warnings],
            request_reason=str(payload.get("request_reason", "")),
            frame_id=str(payload.get("frame_id", "")),
            vlm_duration_seconds=float(payload.get("vlm_duration_seconds", 0.0) or 0.0),
            source=event.source,
            updated_at=event.created_at,
            event_id=event.event_id,
        )


# ---------------------------------------------------------------------------
# Construction from config
# ---------------------------------------------------------------------------


def runtime_state_from_config(config: Any) -> RuntimeState:
    """Create RuntimeState from RuntimeConfig without creating an import cycle."""

    perception = {}
    visual_cache = {}
    if hasattr(config, "raw") and isinstance(config.raw, dict):
        perception = config.raw.get("perception", {}) or {}
        if isinstance(perception, dict):
            visual_cache = perception.get("visual_cache", {}) or {}

    fresh_seconds = float(visual_cache.get("fresh_enough_seconds", 4.0))

    return RuntimeState(
        active_profile=getattr(config, "active_profile", "generic"),
        fallback_profile=getattr(config, "fallback_profile", "generic"),
        active_character=getattr(config, "active_character", ""),
        visual_cache_fresh_seconds=fresh_seconds,
    )


# ---------------------------------------------------------------------------
# Optional smoke test
# ---------------------------------------------------------------------------


if __name__ == "__main__":
    from core.events import (
        speech_finalized,
        visual_state_updated,
        game_event_detected,
        UniversalGameEvent,
    )

    state = RuntimeState(active_profile="generic", active_character="Jinx")
    state.handle_event(speech_finalized("Jinx, what is going on?"))
    state.handle_event(
        visual_state_updated(
            source="vlm",
            visible_app_or_game="Unknown Game",
            screen_mode=ScreenMode.ACTIVE_GAMEPLAY,
            short_caption="The player appears to be moving through a dark area.",
            confidence="medium",
            activity="exploration",
        )
    )
    state.handle_event(
        game_event_detected(
            UniversalGameEvent.DANGER_OR_DAMAGE,
            source="generic_profile",
            description="The screen suggests possible danger nearby.",
            priority=Priority.USEFUL_ADVICE,
        )
    )

    print(state.snapshot())
    print(state.prompt_context())
