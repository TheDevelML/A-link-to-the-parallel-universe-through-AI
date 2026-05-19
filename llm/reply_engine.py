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
    enforce_short_replies: bool = True
    fallback_reply: str = "I lost the thread for a second. Say that again?"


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
            return None
        except Exception as error:  # noqa: BLE001
            self.replies_failed += 1
            self.last_error = str(error)
            self._log_exception("REPLY", "Unexpected reply generation failure", error, event_id=event.event_id)
            return None
        finally:
            self._generation_lock.release()

    # ------------------------------------------------------------------
    # Prompt assembly
    # ------------------------------------------------------------------

    def build_messages(self, event: PipelineEvent) -> List[LLMMessage]:
        prompt_context = dict(event.payload.get("prompt_context", {}) or {})
        runtime_context = self._safe_prompt_context()
        merged_context = {**runtime_context, **prompt_context}

        profile_context = self._profile_context_block(merged_context)
        system_prompt = self.character_manager.build_llm_system_prompt(profile_context)
        user_prompt = self._build_user_prompt(event, merged_context)

        return [
            LLMMessage(role="system", content=system_prompt),
            LLMMessage(role="user", content=user_prompt),
        ]

    def _build_user_prompt(self, event: PipelineEvent, context: Dict[str, Any]) -> str:
        response_mode = str(context.get("response_mode", "normal"))
        max_sentences = int(context.get("max_sentences", 2) or 2)
        allow_banter = bool(context.get("allow_banter", True))
        trigger_payload = dict(context.get("trigger_payload", {}) or {})

        last_user_text = str(context.get("last_user_text", "") or trigger_payload.get("text", ""))
        visual_caption = str(context.get("visual_caption", ""))
        visual_confidence = str(context.get("visual_confidence", "unknown"))
        visual_age = context.get("visual_age_seconds", "unknown")
        screen_mode = str(context.get("screen_mode", "unknown"))
        visible_app = str(context.get("visible_app_or_game", "unknown"))
        notable_event = str(context.get("notable_event", "none"))
        player_state = str(context.get("player_state", "unknown"))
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
        lines.append("Current visual context:")
        lines.append(f"- visible_app_or_game: {visible_app}")
        lines.append(f"- screen_mode: {screen_mode}")
        lines.append(f"- visual_caption: {visual_caption or 'unknown'}")
        lines.append(f"- visual_confidence: {visual_confidence}")
        lines.append(f"- visual_age_seconds: {visual_age}")
        lines.append(f"- player_state: {player_state}")
        lines.append(f"- notable_event: {notable_event}")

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
        lines.append("- Do not claim specific visual details if confidence is low or the visual context is stale.")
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
        cleaned = str(text or "").strip()
        if not cleaned:
            return ""

        if self.settings.enforce_short_replies:
            max_sentences = 2
            prompt_context = dict(event.payload.get("prompt_context", {}) or {})
            try:
                max_sentences = int(prompt_context.get("max_sentences", max_sentences) or max_sentences)
            except (TypeError, ValueError):
                max_sentences = 2
            cleaned = limit_sentences(cleaned, max_sentences=max_sentences)

        return cleaned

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


def limit_sentences(text: str, max_sentences: int) -> str:
    """Conservatively limit a reply to a maximum number of sentences."""

    if max_sentences <= 0:
        return ""

    stripped = " ".join(str(text).split())
    if not stripped:
        return ""

    # Split while keeping sentence punctuation.
    parts = []
    current = []
    for char in stripped:
        current.append(char)
        if char in ".!?":
            sentence = "".join(current).strip()
            if sentence:
                parts.append(sentence)
            current = []
            if len(parts) >= max_sentences:
                break

    if not parts and current:
        return "".join(current).strip()

    if len(parts) < max_sentences and current:
        tail = "".join(current).strip()
        if tail:
            parts.append(tail)

    return " ".join(parts[:max_sentences]).strip()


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
        enforce_short_replies=bool(llm_section.get("enforce_short_replies", True)),
        fallback_reply=str(llm_section.get("fallback_reply", "I lost the thread for a second. Say that again?")),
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
