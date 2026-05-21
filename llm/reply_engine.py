"""
AI Commentator v3.0
llm/reply_engine.py

Purpose:
    Build character-aware prompts from runtime/profile/decision context, call the
    LLM client, and publish REPLY_GENERATED events.

Why this exists:
    LLMClient only knows how to send HTTP requests. ReplyEngine knows how to
    assemble the actual live-commentary prompt using:
        - CharacterManager personality/system prompt
        - ProfileManager domain context
        - RuntimeState current screen/speech/TTS state
        - DecisionEngine prompt context

Design principle:
    The reply engine speaks as the character, but it does not decide whether a
    reply should exist. That decision has already happened in DecisionEngine.
"""

from __future__ import annotations

from dataclasses import dataclass
from threading import Lock, Thread
from typing import Any, Dict, List, Optional
import re
import time

from core.events import EventType, PipelineEvent, Priority, reply_generated
from llm.llm_client import LLMClient, LLMClientError, LLMMessage


@dataclass(frozen=True)
class ReplyEngineSettings:
    """Settings for prompt assembly and reply generation."""

    enabled: bool = True
    max_recent_game_events: int = 5
    max_recent_speech: int = 4
    max_recent_replies: int = 4
    include_raw_visual_warnings: bool = False
    include_rich_visual_context: bool = True
    max_visual_context_chars: int = 2200
    enforce_short_replies: bool = True
    sentence_limit_mode: str = "soft"
    sentence_limit_short_first_words: int = 3

    # Prompt budgeting: use compact prompts during gameplay/background reactions so
    # CPU-bound KoboldCPP does not spend 30-120 seconds reprocessing full character cards.
    compact_prompt_enabled: bool = True
    compact_prompt_modes: tuple[str, ...] = ("active_gameplay", "reaction", "advice")
    compact_prompt_profiles: tuple[str, ...] = ("league",)
    compact_visual_context_chars: int = 900
    compact_profile_context_chars: int = 700

    # Failure policy: do not spam spoken fallback lines when background reactions time out.
    fallback_reply: str = "I lost the thread for a second. Say that again?"
    failure_fallback_reply: str = "I heard you, but my thoughts stalled for a second."
    fallback_cooldown_seconds: float = 60.0
    fallback_for_direct_speech: bool = True
    fallback_for_background_events: bool = False


class ReplyEngine:
    """
    Event-driven LLM reply generator.

    Subscribes to REPLY_REQUESTED and publishes REPLY_GENERATED.
    """

    def __init__(
        self,
        settings: ReplyEngineSettings,
        llm_client: LLMClient,
        runtime_state: Any,
        profile_manager: Any,
        character_manager: Any,
        event_bus: Optional[object] = None,
        logger: Optional[object] = None,
    ) -> None:
        self.settings = settings
        self.llm_client = llm_client
        self.runtime_state = runtime_state
        self.profile_manager = profile_manager
        self.character_manager = character_manager
        self.event_bus = event_bus
        self.logger = logger

        self._generation_lock = Lock()
        self.requests_seen = 0
        self.replies_generated = 0
        self.replies_failed = 0
        self.last_error = ""
        self._last_spoken_fallback_at = 0.0

    # ------------------------------------------------------------------
    # Event bus integration
    # ------------------------------------------------------------------

    def subscribe_to_bus(self, bus: Any) -> None:
        self.event_bus = bus
        bus.subscribe(
            "reply_engine",
            EventType.REPLY_REQUESTED,
            self.handle_event,
            include_stale=False,
        )

    def handle_event(self, event: PipelineEvent) -> None:
        if not self.settings.enabled:
            return

        self.requests_seen += 1

        # LLM generation can take time. Do it outside the event bus worker.
        Thread(
            target=self.generate_for_event,
            args=(event,),
            name="ReplyEngineGenerate",
            daemon=True,
        ).start()

    # ------------------------------------------------------------------
    # Generation
    # ------------------------------------------------------------------

    def generate_for_event(self, event: PipelineEvent) -> Optional[PipelineEvent]:
        if not self._generation_lock.acquire(blocking=False):
            self._log_info(
                "REPLY",
                "Reply generation skipped because another generation is running",
                event_id=event.event_id,
                priority=int(event.priority),
            )
            return None

        try:
            if event.is_stale():
                self._log_info("REPLY", "Reply request stale before generation", event_id=event.event_id)
                return None

            messages = self.build_messages(event)
            max_tokens = self._max_tokens_for_event(event)
            temperature = self._temperature_for_event(event)

            response = self.llm_client.generate(
                messages=messages,
                request_reason=str(event.payload.get("reason", "reply_requested")),
                parent_event_id=event.event_id,
                priority=int(event.priority),
                max_tokens=max_tokens,
                temperature=temperature,
            )

            text = self._finalize_reply_text(response.text, event)
            if not text:
                text = self.settings.fallback_reply

            generated = reply_generated(
                text=text,
                source="reply_engine",
                priority=event.priority if isinstance(event.priority, Priority) else Priority.NORMAL,
                parent_id=event.event_id,
                raw_text=response.raw_text,
                llm_duration_seconds=response.duration_seconds,
                model=response.model,
                provider=response.provider,
                request_reason=response.request_reason,
            )

            # Preserve response mode/context for downstream systems like TTS.
            prompt_context = dict(event.payload.get("prompt_context", {}) or {})
            generated.payload["prompt_context"] = prompt_context
            generated.payload["response_mode"] = str(prompt_context.get("response_mode", event.payload.get("response_mode", "normal")))

            self.replies_generated += 1
            self._publish(generated)
            self._log_info(
                "REPLY",
                "Reply generated",
                text=text,
                priority=int(event.priority),
                parent_event_id=event.event_id,
                duration_seconds=round(response.duration_seconds, 3),
            )
            return generated

        except LLMClientError as error:
            self.replies_failed += 1
            self.last_error = str(error)
            self._log_exception("REPLY", "Reply generation failed", error, event_id=event.event_id)
            return self._publish_fallback_reply(event, error, failure_type="llm_client_error")
        except Exception as error:  # noqa: BLE001
            self.replies_failed += 1
            self.last_error = str(error)
            self._log_exception("REPLY", "Unexpected reply generation failure", error, event_id=event.event_id)
            return self._publish_fallback_reply(event, error, failure_type="unexpected_reply_error")
        finally:
            self._generation_lock.release()

    # ------------------------------------------------------------------
    # Prompt assembly
    # ------------------------------------------------------------------

    def build_messages(self, event: PipelineEvent) -> List[LLMMessage]:
        prompt_context = dict(event.payload.get("prompt_context", {}) or {})
        runtime_context = self._safe_prompt_context()
        merged_context = {**runtime_context, **prompt_context}

        prompt_mode = self._prompt_mode_for_event(event, merged_context)
        merged_context["reply_prompt_mode"] = prompt_mode

        profile_context = self._profile_context_block(merged_context)
        if prompt_mode == "compact":
            profile_context = _limit_text(profile_context, self.settings.compact_profile_context_chars)
            if hasattr(self.character_manager, "build_compact_llm_system_prompt"):
                system_prompt = self.character_manager.build_compact_llm_system_prompt(profile_context)
            else:
                system_prompt = self.character_manager.build_llm_system_prompt(profile_context)
        else:
            system_prompt = self.character_manager.build_llm_system_prompt(profile_context)

        user_prompt = self._build_user_prompt(event, merged_context)

        return [
            LLMMessage(role="system", content=system_prompt),
            LLMMessage(role="user", content=user_prompt),
        ]

    def _prompt_mode_for_event(self, event: PipelineEvent, context: Dict[str, Any]) -> str:
        """Choose full vs compact prompt assembly for this reply."""

        if not self.settings.compact_prompt_enabled:
            return "full"

        explicit = str(context.get("reply_prompt_mode", "") or context.get("prompt_mode", "")).strip().lower()
        if explicit in {"compact", "full"}:
            return explicit

        response_mode = str(context.get("response_mode", "normal")).lower()
        active_profile = str(context.get("active_profile", context.get("profile", ""))).lower()
        screen_mode = str(context.get("screen_mode", "")).lower()
        trigger = str(context.get("decision_trigger", context.get("trigger_event_type", ""))).lower()

        if response_mode in self.settings.compact_prompt_modes:
            return "compact"

        if active_profile in self.settings.compact_prompt_profiles and screen_mode in {
            "active_gameplay",
            "inventory_or_shop",
            "lobby",
            "loading",
            "main_menu",
            "death_or_failure",
            "victory_or_success",
            "post_game",
        }:
            return "compact"

        if trigger in {"game_event", "visual_state_updated_after_pending_intent", "visual_cache_used"}:
            return "compact"

        return "full"

    def _build_user_prompt(self, event: PipelineEvent, context: Dict[str, Any]) -> str:
        if str(context.get("reply_prompt_mode", "full")).lower() == "compact":
            return self._build_compact_user_prompt(event, context)

        response_mode = str(context.get("response_mode", "normal"))
        max_sentences = int(context.get("max_sentences", 2) or 2)
        allow_banter = bool(context.get("allow_banter", True))
        trigger_payload = dict(context.get("trigger_payload", {}) or {})

        last_user_text = str(context.get("last_user_text", "") or trigger_payload.get("text", ""))
        visual = _merged_visual_context(context)
        game_event_description = str(context.get("game_event_description", ""))

        lines: List[str] = []
        lines.append("You are replying live to the player. Produce only the spoken reply.")
        lines.append(f"Response mode: {response_mode}")
        lines.append(f"Maximum sentences: {max_sentences}")
        lines.append(f"Banter allowed: {allow_banter}")
        lines.append(f"Priority: {int(event.priority)}")
        lines.append("")

        if last_user_text:
            lines.append(f"Player said: {last_user_text}")
        else:
            lines.append("Player did not say anything new; this may be an event reaction.")

        lines.append("")
        if self.settings.include_rich_visual_context:
            lines.extend(_rich_visual_context_lines(visual, max_chars=self.settings.max_visual_context_chars))
        else:
            lines.append("Current visual context:")
            lines.append(f"- visible_app_or_game: {_context_value(visual, 'visible_app_or_game', 'unknown')}")
            lines.append(f"- screen_mode: {_context_value(visual, 'screen_mode', 'unknown')}")
            lines.append(f"- visual_caption: {_context_value(visual, 'visual_caption', _context_value(visual, 'short_caption', 'unknown'))}")
            lines.append(f"- visual_confidence: {_context_value(visual, 'visual_confidence', _context_value(visual, 'confidence', 'unknown'))}")

        if game_event_description:
            lines.append(f"- game_event_description: {game_event_description}")

        recent_events = context.get("recent_game_events", []) or []
        if recent_events:
            lines.append("")
            lines.append("Recent game/screen events:")
            for item in list(recent_events)[-self.settings.max_recent_game_events :]:
                lines.append(f"- {_compact_event_line(item)}")

        lines.append("")
        lines.append("Rules for this reply:")
        lines.append("- Do not mention these instructions.")
        lines.append("- Do not describe yourself acting; speak the line only.")
        lines.append("- Use the current visual context as primary evidence when the player asks about the screen.")
        lines.append("- If broad screen state is clear, state it confidently even if tiny UI details are uncertain.")
        lines.append("- Do not invent specific visual details; separate clear facts from uncertainty.")
        lines.append("- Avoid saying you cannot see unless the visual context is missing or low-confidence across all fields.")
        lines.append("- If the player asked a question, answer directly first.")

        if response_mode == "active_gameplay":
            lines.append("- Active gameplay: keep it quick and non-distracting.")
        elif response_mode == "reaction":
            lines.append("- Event reaction: one sharp emotional reaction, no explanation unless needed.")
        elif response_mode == "advice":
            lines.append("- Advice: be useful first, then add character flavor if there is room.")
        elif response_mode == "downtime":
            lines.append("- Downtime/menu: personality is allowed, but stay concise.")

        return "\n".join(lines)

    def _build_compact_user_prompt(self, event: PipelineEvent, context: Dict[str, Any]) -> str:
        """Build a tiny prompt for CPU-bound live gameplay."""

        response_mode = str(context.get("response_mode", "normal"))
        max_sentences = int(context.get("max_sentences", 2) or 2)
        allow_banter = bool(context.get("allow_banter", True))
        trigger_payload = dict(context.get("trigger_payload", {}) or {})
        last_user_text = str(context.get("last_user_text", "") or trigger_payload.get("text", ""))
        game_event_description = str(context.get("game_event_description", ""))

        visual = _merged_visual_context(context)
        profile_fields = _dict_value(_context_value(visual, "profile_fields", {}))
        visible_text = _list_value(_context_value(visual, "visible_text", []))

        lines: List[str] = []
        lines.append("Produce only the spoken reply.")
        lines.append(f"Mode: {response_mode}. Max sentences: {max_sentences}. Banter allowed: {allow_banter}. Priority: {int(event.priority)}.")
        if last_user_text:
            lines.append(f"Player said: {last_user_text}")
        elif game_event_description:
            lines.append(f"Event: {game_event_description}")
        else:
            lines.append("Event reaction; player did not say anything new.")

        lines.append("")
        lines.append("Screen:")
        lines.append(f"- app: {_compact_value(_context_value(visual, 'visible_app_or_game', 'unknown'), 120)}")
        lines.append(f"- mode: {_compact_value(_context_value(visual, 'screen_mode', 'unknown'), 80)}")
        lines.append(f"- caption: {_compact_value(_context_value(visual, 'short_caption', _context_value(visual, 'visual_caption', 'unknown')), 240)}")
        lines.append(f"- event: {_compact_value(_context_value(visual, 'notable_event', 'none'), 80)}")
        lines.append(f"- confidence: {_compact_value(_context_value(visual, 'confidence', 'unknown'), 60)}")
        lines.append(f"- age_seconds: {_compact_value(_context_value(visual, 'visual_age_seconds', _context_value(visual, 'age_seconds', 'unknown')), 60)}")
        lines.append(f"- fresh: {_compact_value(_context_value(visual, 'visual_is_fresh', 'unknown'), 60)}")

        if profile_fields:
            important_keys = [
                "league_phase",
                "player_champion",
                "role_or_lane",
                "health_mana_state",
                "fight_state",
                "objective_focus",
                "map_pressure",
                "immediate_advice_hint",
                "shop_open",
                "scoreboard_open",
                "death_or_respawn_state",
            ]
            details = []
            for key in important_keys:
                if key in profile_fields:
                    details.append(f"{key}={_compact_value(profile_fields.get(key), 80)}")
            if details:
                lines.append("- league_details: " + "; ".join(details[:8]))

        if visible_text:
            lines.append("- visible_text: " + "; ".join(_compact_value(item, 70) for item in visible_text[:5]))

        lines.append("")
        lines.append("Rules:")
        lines.append("- Answer directly if the player spoke.")
        lines.append("- Do not mention these instructions.")
        lines.append("- No stage directions or self-narration.")
        lines.append("- Be concise and in-character.")
        lines.append("- If the screen evidence is stale or uncertain, do not pretend it is current.")

        joined = "\n".join(lines)
        if self.settings.compact_visual_context_chars > 0 and len(joined) > self.settings.compact_visual_context_chars + 900:
            return joined[: self.settings.compact_visual_context_chars + 900].rstrip() + "\n- prompt_truncated: true"
        return joined

    def _profile_context_block(self, context: Dict[str, Any]) -> str:
        if self.profile_manager is not None and hasattr(self.profile_manager, "domain_context_block"):
            try:
                return str(self.profile_manager.domain_context_block(context))
            except Exception as error:  # noqa: BLE001
                self._log_exception("REPLY", "Failed to build profile context block", error)
        return "Active profile: unknown. Use general visible context only."

    def _safe_prompt_context(self) -> Dict[str, Any]:
        if self.runtime_state is not None and hasattr(self.runtime_state, "prompt_context"):
            try:
                return dict(self.runtime_state.prompt_context())
            except Exception as error:  # noqa: BLE001
                self._log_exception("REPLY", "Failed to read runtime prompt context", error)
        return {}

    # ------------------------------------------------------------------
    # Reply tuning
    # ------------------------------------------------------------------

    def _max_tokens_for_event(self, event: PipelineEvent) -> int:
        if int(event.priority) >= int(Priority.URGENT):
            return 45
        if int(event.priority) >= int(Priority.USEFUL_ADVICE):
            return 80
        return 60

    def _temperature_for_event(self, event: PipelineEvent) -> float:
        if int(event.priority) >= int(Priority.USEFUL_ADVICE):
            return 0.65
        return 0.8

    def _finalize_reply_text(self, text: str, event: PipelineEvent) -> str:
        cleaned = normalize_reply_for_speech(str(text or "").strip())
        if not cleaned:
            return ""

        original_cleaned = cleaned

        if self.settings.enforce_short_replies:
            max_sentences = 2
            prompt_context = dict(event.payload.get("prompt_context", {}) or {})
            try:
                max_sentences = int(prompt_context.get("max_sentences", max_sentences) or max_sentences)
            except (TypeError, ValueError):
                max_sentences = 2

            cleaned = limit_sentences(
                cleaned,
                max_sentences=max_sentences,
                mode=self.settings.sentence_limit_mode,
                short_first_sentence_words=self.settings.sentence_limit_short_first_words,
            )

        if cleaned != original_cleaned:
            self._log_info(
                "REPLY",
                "Reply shortened for live speech",
                original_text=original_cleaned,
                shortened_text=cleaned,
                parent_event_id=event.event_id,
            )

        return cleaned


    def _publish_fallback_reply(self, event: PipelineEvent, error: BaseException, failure_type: str) -> Optional[PipelineEvent]:
        """Publish a fallback only when it helps the user.

        Background visual reactions are allowed to fail silently. Repeating "my
        thoughts stalled" makes the system feel broken and also steals TTS time.
        Direct user speech may get one spoken fallback, rate-limited.
        """

        prompt_context = dict(event.payload.get("prompt_context", {}) or {})
        response_mode = str(prompt_context.get("response_mode", event.payload.get("response_mode", "normal")))
        last_user_text = str(prompt_context.get("last_user_text", "") or "")
        trigger = str(prompt_context.get("decision_trigger", prompt_context.get("trigger_event_type", "")) or "")
        priority = event.priority if isinstance(event.priority, Priority) else Priority.NORMAL

        if not self._should_publish_fallback(
            last_user_text=last_user_text,
            trigger=trigger,
            response_mode=response_mode,
            priority=priority,
        ):
            self._log_info(
                "REPLY",
                "LLM failure fallback suppressed",
                failure_type=failure_type,
                error=str(error),
                response_mode=response_mode,
                trigger=trigger,
                has_user_text=bool(last_user_text),
                parent_event_id=event.event_id,
            )
            return None

        now = time.time()
        if now - self._last_spoken_fallback_at < self.settings.fallback_cooldown_seconds:
            self._log_info(
                "REPLY",
                "LLM failure fallback suppressed by cooldown",
                cooldown_seconds=self.settings.fallback_cooldown_seconds,
                failure_type=failure_type,
                parent_event_id=event.event_id,
            )
            return None

        self._last_spoken_fallback_at = now
        text = self.settings.failure_fallback_reply or self.settings.fallback_reply

        generated = reply_generated(
            text=text,
            source="reply_engine_fallback",
            priority=priority,
            parent_id=event.event_id,
            raw_text="",
            llm_duration_seconds=0.0,
            model=getattr(self.llm_client, "settings", None).model if hasattr(getattr(self.llm_client, "settings", None), "model") else "unknown",
            provider="fallback",
            request_reason=failure_type,
        )
        generated.payload["prompt_context"] = prompt_context
        generated.payload["response_mode"] = response_mode
        generated.payload["fallback_error"] = str(error)

        self._publish(generated)
        self._log_info(
            "REPLY",
            "Fallback reply generated after LLM failure",
            text=text,
            failure_type=failure_type,
            error=str(error),
            parent_event_id=event.event_id,
        )
        return generated

    def _should_publish_fallback(
        self,
        last_user_text: str,
        trigger: str,
        response_mode: str,
        priority: Priority,
    ) -> bool:
        if last_user_text:
            return self.settings.fallback_for_direct_speech

        if not self.settings.fallback_for_background_events:
            return False

        if trigger == "game_event" or response_mode == "reaction":
            return False

        return int(priority) >= int(Priority.USEFUL_ADVICE)


    # ------------------------------------------------------------------
    # Stats/logging/events
    # ------------------------------------------------------------------

    def stats(self) -> Dict[str, Any]:
        return {
            "enabled": self.settings.enabled,
            "requests_seen": self.requests_seen,
            "replies_generated": self.replies_generated,
            "replies_failed": self.replies_failed,
            "last_error": self.last_error,
            "llm_client": self.llm_client.stats() if hasattr(self.llm_client, "stats") else None,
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


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------



def _merged_visual_context(context: Dict[str, Any]) -> Dict[str, Any]:
    """Collect visual state from both nested and top-level context fields."""

    visual: Dict[str, Any] = {}
    for key in ("visual_context", "latest_visual_state", "current_visual_state", "visual_state"):
        value = context.get(key)
        if isinstance(value, dict):
            visual.update(value)

    # Top-level runtime_state.prompt_context() often flattens visual fields.
    for key, value in context.items():
        if key.startswith("visual_") or key in {
            "visible_app_or_game",
            "screen_mode",
            "short_caption",
            "activity",
            "visible_text",
            "player_state",
            "notable_event",
            "urgency",
            "confidence",
            "profile_fields",
            "raw",
            "parse_warnings",
            "frame_id",
            "request_reason",
            "vlm_duration_seconds",
            "visual_age_seconds",
            "visual_is_fresh",
        }:
            visual[key] = value

    return visual


def _rich_visual_context_lines(visual: Dict[str, Any], max_chars: int = 2200) -> List[str]:
    """Format a dense but bounded visual context block for the LLM."""

    visual_age = _context_value(visual, "visual_age_seconds", _context_value(visual, "age_seconds", "unknown")) if visual else "unknown"
    visual_is_fresh = str(_context_value(visual, "visual_is_fresh", _context_value(visual, "is_current", "unknown"))).lower() in ("true", "1", "yes")
    header = "Current visual context:" if visual_is_fresh else "Latest visual context, possibly stale:"

    lines: List[str] = [header]

    if not visual:
        lines.append("- status: no visual context is currently available")
        return lines

    if not visual_is_fresh:
        lines.append("- freshness_warning: this visual state is not fresh; do not describe it as the current screen unless the player asked about a past/last-known state.")

    def add(label: str, value: Any, default: str = "unknown") -> None:
        text = _compact_value(value if value not in (None, "") else default, max_chars=360)
        if text and text != "unknown":
            lines.append(f"- {label}: {text}")
        elif label in {"visible_app_or_game", "screen_mode", "confidence"}:
            lines.append(f"- {label}: {default}")

    add("visible_app_or_game", _context_value(visual, "visible_app_or_game", "unknown"))
    add("screen_mode", _context_value(visual, "screen_mode", "unknown"))
    add("activity", _context_value(visual, "activity", "unknown"))
    add("caption", _context_value(visual, "short_caption", _context_value(visual, "visual_caption", "unknown")))
    add("confidence", _context_value(visual, "confidence", _context_value(visual, "visual_confidence", "unknown")))
    add("visual_age_seconds", _context_value(visual, "visual_age_seconds", "unknown"))
    add("visual_is_fresh", _context_value(visual, "visual_is_fresh", "unknown"))
    add("player_state", _context_value(visual, "player_state", "unknown"))
    add("notable_event", _context_value(visual, "notable_event", "none"))
    add("urgency", _context_value(visual, "urgency", "unknown"))
    add("request_reason", _context_value(visual, "request_reason", "unknown"))
    add("frame_id", _context_value(visual, "frame_id", ""))
    add("vlm_duration_seconds", _context_value(visual, "vlm_duration_seconds", ""))

    visible_text = _list_value(_context_value(visual, "visible_text", []))
    if visible_text:
        lines.append("- visible_text:")
        for item in visible_text[:10]:
            lines.append(f"  - {_compact_value(item, max_chars=160)}")

    profile_fields = _dict_value(_context_value(visual, "profile_fields", {}))
    if profile_fields:
        lines.append("- profile_fields / extra VLM details:")
        for key in sorted(profile_fields.keys())[:16]:
            lines.append(f"  - {key}: {_compact_value(profile_fields[key], max_chars=260)}")

    raw = _dict_value(_context_value(visual, "raw", {}))
    if raw:
        raw_details = {
            key: value
            for key, value in raw.items()
            if key not in {
                "visible_app_or_game",
                "screen_mode",
                "activity",
                "visible_text",
                "player_state",
                "notable_event",
                "urgency",
                "confidence",
                "short_caption",
            }
        }
        if raw_details:
            lines.append("- raw_vlm_extra_details:")
            for key in sorted(raw_details.keys())[:12]:
                lines.append(f"  - {key}: {_compact_value(raw_details[key], max_chars=220)}")

    warnings = _list_value(_context_value(visual, "parse_warnings", []))
    if warnings:
        lines.append("- visual_parse_warnings:")
        for warning in warnings[:5]:
            lines.append(f"  - {_compact_value(warning, max_chars=160)}")

    # Keep the context from swallowing the whole LLM prompt.
    joined = "\n".join(lines)
    if max_chars > 0 and len(joined) > max_chars:
        trimmed = joined[:max_chars].rstrip()
        trimmed += "\n- visual_context_truncated: true"
        return trimmed.splitlines()

    return lines


def _context_value(data: Dict[str, Any], key: str, default: Any = "") -> Any:
    return data.get(key, default) if isinstance(data, dict) else default


def _dict_value(value: Any) -> Dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _list_value(value: Any) -> List[Any]:
    if isinstance(value, list):
        return value
    if isinstance(value, tuple):
        return list(value)
    if value in (None, ""):
        return []
    return [value]


def _limit_text(text: str, max_chars: int) -> str:
    compact = " ".join(str(text or "").split())
    if max_chars <= 0 or len(compact) <= max_chars:
        return compact
    return compact[: max(0, max_chars - 3)].rstrip() + "..."


def _compact_value(value: Any, max_chars: int = 220) -> str:
    if isinstance(value, dict):
        parts = [f"{key}={_compact_value(val, max_chars=80)}" for key, val in list(value.items())[:10]]
        text = "; ".join(parts)
    elif isinstance(value, (list, tuple)):
        text = "; ".join(_compact_value(item, max_chars=80) for item in list(value)[:10])
    else:
        text = str(value)

    text = " ".join(text.split())
    if len(text) > max_chars:
        return text[: max_chars - 3].rstrip() + "..."
    return text


def normalize_reply_for_speech(text: str) -> str:
    """Normalize raw LLM prose before sentence limiting.

    This is intentionally separate from the TTS sanitizer. Reply finalization
    decides what text survives, so ellipses and punctuation clusters must be
    normalized before sentence counting. Otherwise text such as "How...sweet"
    becomes fake sentences like "How. .".
    """

    cleaned = str(text or "").strip()
    if not cleaned:
        return ""

    # Remove common role prefixes that sometimes leak from chat templates.
    cleaned = re.sub(r"^\s*(assistant|character|ai|bot)\s*:\s*", "", cleaned, flags=re.IGNORECASE)

    # Normalize invisible/control characters and whitespace.
    cleaned = cleaned.replace("\ufeff", " ").replace("\u200b", " ").replace("\u200c", " ").replace("\u200d", " ")
    cleaned = " ".join(cleaned.split())

    # Ellipses are pauses, not sentence boundaries. Convert before splitting.
    cleaned = cleaned.replace("…", ", ")
    cleaned = re.sub(r"\.{3,}", ", ", cleaned)
    cleaned = re.sub(r"(?<!\d)\.\.(?!\d)", ". ", cleaned)

    # Normalize dramatic punctuation clusters into one readable boundary.
    cleaned = re.sub(r"\?!+|\!\?+", "?", cleaned)
    cleaned = re.sub(r"\?{2,}", "?", cleaned)
    cleaned = re.sub(r"\!{2,}", "!", cleaned)

    # Em dashes are spoken pauses.
    cleaned = cleaned.replace("—", ", ").replace("–", ", ")

    # Remove markdown/action wrappers that should not be spoken.
    cleaned = cleaned.replace("```", " ").replace("`", " ")
    cleaned = cleaned.replace("*", "").replace("_", "")
    cleaned = re.sub(r"<[^>]{1,80}>", " ", cleaned)

    # Clean punctuation spacing.
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    cleaned = re.sub(r"\s+([,.;:!?])", r"\1", cleaned)
    cleaned = re.sub(r"([,;:])(?=\S)", r"\1 ", cleaned)
    cleaned = re.sub(r"(^|\s)[.,;:]+(?=\s|$)", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()

    return cleaned


def limit_sentences(
    text: str,
    max_sentences: int,
    mode: str = "soft",
    short_first_sentence_words: int = 3,
) -> str:
    """Limit replies without treating ellipses/fragments as hard cut points.

    The previous implementation split on every '.', '!', and '?'. That made
    replies like "For me? How...sweet." become "For me? How. ." after the
    sentence limit. This version:
      - normalizes ellipses before counting;
      - keeps punctuation clusters together;
      - avoids common abbreviation periods;
      - optionally allows one extra sentence when the first sentence is a tiny
        reaction fragment, which sounds much more natural in voice.
    """

    if max_sentences <= 0:
        return ""

    cleaned = normalize_reply_for_speech(text)
    if not cleaned:
        return ""

    sentences = split_spoken_sentences(cleaned)
    if not sentences:
        return cleaned

    effective_limit = max_sentences

    if mode.lower() == "soft" and max_sentences <= 2 and len(sentences) > max_sentences:
        first_words = _word_count(sentences[0])
        # A first sentence like "For me?" or "Really?" is a reaction fragment.
        # Let one more sentence through so the spoken line does not feel chopped.
        if 0 < first_words <= max(1, int(short_first_sentence_words)):
            effective_limit += 1

    selected = sentences[:effective_limit]
    return " ".join(selected).strip()


def split_spoken_sentences(text: str) -> List[str]:
    """Split text into spoken sentences with lightweight punctuation awareness."""

    cleaned = normalize_reply_for_speech(text)
    if not cleaned:
        return []

    abbreviations = {
        "mr", "mrs", "ms", "dr", "prof", "sr", "jr", "vs", "etc",
        "e.g", "i.e", "a.m", "p.m", "u.s", "u.k",
    }

    sentences: List[str] = []
    start = 0
    length = len(cleaned)
    i = 0

    while i < length:
        char = cleaned[i]
        if char not in ".!?":
            i += 1
            continue

        # Consume punctuation clusters, e.g. "?!" or "!!".
        end = i + 1
        while end < length and cleaned[end] in ".!?":
            end += 1

        before = cleaned[start:end].strip()
        prev_word = _previous_word(before).lower().rstrip(".")
        if char == "." and prev_word in abbreviations:
            i = end
            continue

        # Treat as a boundary if it is the end, or followed by whitespace/quote.
        j = end
        while j < length and cleaned[j] in "\"')]}":
            j += 1

        if j >= length or cleaned[j].isspace():
            sentence = cleaned[start:j].strip()
            if _has_spoken_content(sentence):
                sentences.append(sentence)
            start = j
            while start < length and cleaned[start].isspace():
                start += 1
            i = start
            continue

        i = end

    tail = cleaned[start:].strip()
    if _has_spoken_content(tail):
        sentences.append(tail)

    return sentences


def _previous_word(text: str) -> str:
    match = re.search(r"([A-Za-z](?:[A-Za-z]|\.)*)[.!?]*\s*$", text)
    return match.group(1) if match else ""


def _has_spoken_content(text: str) -> bool:
    return bool(re.search(r"[A-Za-z0-9]", str(text or "")))


def _word_count(text: str) -> int:
    return len(re.findall(r"[A-Za-z0-9']+", str(text or "")))


def _compact_event_line(item: Any) -> str:
    if not isinstance(item, dict):
        text = str(item)
        return text[:220]

    payload = item.get("payload", {}) if isinstance(item.get("payload", {}), dict) else {}
    event_type = item.get("event_type", "event")
    category = payload.get("event_category") or payload.get("notable_event") or ""
    desc = payload.get("description") or payload.get("short_caption") or ""

    line = f"{event_type}"
    if category:
        line += f"/{category}"
    if desc:
        line += f": {desc}"
    return line[:220]


# ---------------------------------------------------------------------------
# Construction from config
# ---------------------------------------------------------------------------


def reply_settings_from_config(config: Any) -> ReplyEngineSettings:
    # Most reply behavior currently comes from character/profile/response_policy.
    # This hook exists so future config can tune reply-engine-specific behavior.
    raw = getattr(config, "raw", {}) if hasattr(config, "raw") else {}
    llm_section = raw.get("reply_engine", {}) if isinstance(raw, dict) else {}

    return ReplyEngineSettings(
        enabled=bool(llm_section.get("enabled", True)),
        max_recent_game_events=int(llm_section.get("max_recent_game_events", 5)),
        max_recent_speech=int(llm_section.get("max_recent_speech", 4)),
        max_recent_replies=int(llm_section.get("max_recent_replies", 4)),
        include_raw_visual_warnings=bool(llm_section.get("include_raw_visual_warnings", False)),
        include_rich_visual_context=bool(llm_section.get("include_rich_visual_context", True)),
        max_visual_context_chars=int(llm_section.get("max_visual_context_chars", 2200)),
        enforce_short_replies=bool(llm_section.get("enforce_short_replies", True)),
        sentence_limit_mode=str(llm_section.get("sentence_limit_mode", "soft")),
        sentence_limit_short_first_words=int(llm_section.get("sentence_limit_short_first_words", 3)),
        compact_prompt_enabled=bool(llm_section.get("compact_prompt_enabled", True)),
        compact_prompt_modes=tuple(str(item) for item in llm_section.get("compact_prompt_modes", ["active_gameplay", "reaction", "advice"])),
        compact_prompt_profiles=tuple(str(item) for item in llm_section.get("compact_prompt_profiles", ["league"])),
        compact_visual_context_chars=int(llm_section.get("compact_visual_context_chars", 900)),
        compact_profile_context_chars=int(llm_section.get("compact_profile_context_chars", 700)),
        fallback_reply=str(llm_section.get("fallback_reply", "I lost the thread for a second. Say that again?")),
        failure_fallback_reply=str(llm_section.get("failure_fallback_reply", "I heard you, but my thoughts stalled for a second.")),
        fallback_cooldown_seconds=float(llm_section.get("fallback_cooldown_seconds", 60.0)),
        fallback_for_direct_speech=bool(llm_section.get("fallback_for_direct_speech", True)),
        fallback_for_background_events=bool(llm_section.get("fallback_for_background_events", False)),
    )


def reply_engine_from_config(
    config: Any,
    llm_client: LLMClient,
    runtime_state: Any,
    profile_manager: Any,
    character_manager: Any,
    event_bus: Optional[object] = None,
    logger: Optional[object] = None,
) -> ReplyEngine:
    return ReplyEngine(
        settings=reply_settings_from_config(config),
        llm_client=llm_client,
        runtime_state=runtime_state,
        profile_manager=profile_manager,
        character_manager=character_manager,
        event_bus=event_bus,
        logger=logger,
    )


# ---------------------------------------------------------------------------
# Optional smoke test
# ---------------------------------------------------------------------------


if __name__ == "__main__":
    print("ReplyEngine smoke test requires LLMClient, RuntimeState, ProfileManager, CharacterManager, and EventBus.")
