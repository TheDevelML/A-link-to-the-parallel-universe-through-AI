"""
AI Commentator v3.0
character/manager.py

Purpose:
    Manage the active character for the pipeline.

Why this exists:
    Character loading should not be scattered across the LLM engine, main
    orchestrator, and config code. The CharacterManager owns the current
    character card, the generated character prompt, and future character switching.

Design principle:
    The character manager knows personality.
    The profile manager knows game/app domain context.
    The reply engine combines both when asking the LLM to speak.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from threading import RLock
from typing import Any, Dict, List, Optional

from character.card_loader import (
    CharacterCard,
    CharacterCardError,
    CharacterCardLoader,
    CharacterPromptOptions,
    build_character_system_prompt,
    character_loader_from_config,
    prompt_options_from_config,
)
from core.events import Confidence, EventType, PipelineEvent, Priority


@dataclass(frozen=True)
class CharacterManagerSettings:
    """Settings for active character behavior."""

    active_character: str
    allow_character_switching: bool = True


class CharacterManager:
    """
    Runtime manager for the active character card and character prompt.

    Responsibilities:
        - Load the configured character card
        - Build and cache the character system prompt
        - Expose prompt/personality info to the LLM engine
        - Support future character switching
        - Log and publish character changes when connected to services
    """

    def __init__(
        self,
        loader: CharacterCardLoader,
        settings: CharacterManagerSettings,
        prompt_options: Optional[CharacterPromptOptions] = None,
        logger: Optional[object] = None,
        event_bus: Optional[object] = None,
    ) -> None:
        self.loader = loader
        self.settings = settings
        self.prompt_options = prompt_options or CharacterPromptOptions()
        self.logger = logger
        self.event_bus = event_bus
        self._lock = RLock()

        self._card: Optional[CharacterCard] = None
        self._system_prompt: str = ""
        self._active_name: str = ""

        self.load_character(settings.active_character, reason="startup")

    # ------------------------------------------------------------------
    # Public access
    # ------------------------------------------------------------------

    @property
    def active_name(self) -> str:
        with self._lock:
            return self._active_name

    @property
    def card(self) -> CharacterCard:
        with self._lock:
            if self._card is None:
                raise CharacterCardError("No active character is loaded.")
            return self._card

    @property
    def system_prompt(self) -> str:
        with self._lock:
            return self._system_prompt

    def list_available_characters(self) -> List[str]:
        """Return available card names without file extensions."""
        return [path.stem for path in self.loader.list_cards()]

    def character_context(self) -> Dict[str, Any]:
        """Return compact character context for diagnostics or prompt assembly."""
        with self._lock:
            card = self.card
            return {
                "name": card.name,
                "source_path": str(card.source_path) if card.source_path else None,
                "short_identity": card.short_identity(),
                "tags": list(card.tags),
                "has_description": bool(card.description),
                "has_personality": bool(card.personality),
                "has_scenario": bool(card.scenario),
                "has_examples": bool(card.message_examples),
                "prompt_length_chars": len(self._system_prompt),
            }

    # ------------------------------------------------------------------
    # Loading and switching
    # ------------------------------------------------------------------

    def load_character(self, name_or_path: str | Path, reason: str = "manual") -> CharacterCard:
        """Load a character card and make it active."""

        try:
            card = self.loader.load(name_or_path)
            prompt = build_character_system_prompt(card, self.prompt_options)
        except Exception as error:
            self._log_exception(
                "CHARACTER",
                "Character load failed",
                error,
                requested=str(name_or_path),
                reason=reason,
            )
            raise

        with self._lock:
            old_name = self._active_name
            self._card = card
            self._system_prompt = prompt
            self._active_name = card.name

        self._log_info(
            "CHARACTER",
            "Character loaded",
            character=card.name,
            requested=str(name_or_path),
            source_path=str(card.source_path) if card.source_path else None,
            reason=reason,
            prompt_length_chars=len(prompt),
        )

        self._publish_character_changed(
            old_character=old_name,
            new_character=card.name,
            source_path=str(card.source_path) if card.source_path else None,
            reason=reason,
        )

        return card

    def switch_character(self, name_or_path: str | Path, reason: str = "manual_switch") -> CharacterCard:
        """Switch active character if switching is allowed."""

        if not self.settings.allow_character_switching:
            raise CharacterCardError("Character switching is disabled by config.")

        return self.load_character(name_or_path, reason=reason)

    def rebuild_prompt(self, prompt_options: Optional[CharacterPromptOptions] = None) -> str:
        """
        Rebuild the active character prompt.

        Useful if settings change at runtime, such as reply length or narration
        rules. Returns the rebuilt prompt.
        """

        with self._lock:
            card = self.card
            if prompt_options is not None:
                self.prompt_options = prompt_options
            self._system_prompt = build_character_system_prompt(card, self.prompt_options)
            prompt = self._system_prompt

        self._log_info(
            "CHARACTER",
            "Character prompt rebuilt",
            character=card.name,
            prompt_length_chars=len(prompt),
        )
        return prompt

    # ------------------------------------------------------------------
    # Event bus integration
    # ------------------------------------------------------------------

    def subscribe_to_bus(self, bus: Any) -> None:
        """
        Subscribe to future character command events.

        The actual spoken-command parser will arrive later. This hook is here so
        the manager already fits the event-driven architecture.
        """

        self.event_bus = bus

        def on_user_command(event: PipelineEvent) -> None:
            command = str(event.payload.get("command", event.payload.get("text", ""))).lower()
            requested_character = event.payload.get("character") or event.payload.get("requested_character")

            if "switch character" in command and requested_character:
                try:
                    self.switch_character(str(requested_character), reason="user_command")
                except Exception as error:  # noqa: BLE001 - command failure should be logged, not fatal
                    self._log_exception(
                        "CHARACTER",
                        "Character switch command failed",
                        error,
                        requested=str(requested_character),
                    )

        bus.subscribe(
            "character_manager_commands",
            EventType.USER_COMMAND_DETECTED,
            on_user_command,
            include_stale=False,
        )

    # ------------------------------------------------------------------
    # Prompt composition helpers
    # ------------------------------------------------------------------

    def build_llm_system_prompt(self, profile_context_block: str = "") -> str:
        """
        Return the system prompt the LLM should use.

        This combines character rules with a separate profile/domain block.
        The profile block must not override character identity; it only tells the
        character what kind of screen/app context they are interpreting.
        """

        with self._lock:
            character_prompt = self._system_prompt

        if not profile_context_block.strip():
            return character_prompt

        return (
            character_prompt
            + "\n\n"
            + "Current domain/profile context:\n"
            + profile_context_block.strip()
        )

    # ------------------------------------------------------------------
    # Logging/event helpers
    # ------------------------------------------------------------------

    def _publish_character_changed(
        self,
        old_character: str,
        new_character: str,
        source_path: Optional[str],
        reason: str,
    ) -> None:
        if self.event_bus is None or not hasattr(self.event_bus, "publish"):
            return

        self.event_bus.publish(
            PipelineEvent(
                event_type=EventType.SYSTEM_WARNING,
                source="character_manager",
                payload={
                    "message": "character_changed",
                    "old_character": old_character,
                    "new_character": new_character,
                    "source_path": source_path,
                    "reason": reason,
                },
                priority=Priority.NORMAL,
                confidence=Confidence.CONFIRMED,
                stale_after_seconds=20.0,
            )
        )

    def _log_info(self, component: str, message: str, **fields: Any) -> None:
        if self.logger is not None and hasattr(self.logger, "info"):
            self.logger.info(component, message, **fields)

    def _log_exception(self, component: str, message: str, error: BaseException, **fields: Any) -> None:
        if self.logger is not None and hasattr(self.logger, "exception"):
            self.logger.exception(component, message, error, **fields)
        elif self.logger is not None and hasattr(self.logger, "error"):
            self.logger.error(component, f"{message}: {error}", **fields)


# ---------------------------------------------------------------------------
# Construction from config
# ---------------------------------------------------------------------------


def character_manager_from_config(
    config: Any,
    logger: Optional[object] = None,
    event_bus: Optional[object] = None,
) -> CharacterManager:
    """Create and initialize CharacterManager from RuntimeConfig."""

    raw = getattr(config, "raw", {}) if hasattr(config, "raw") else {}
    character_section = raw.get("character", {}) if isinstance(raw, dict) else {}

    active_character = str(
        character_section.get(
            "active_character",
            getattr(config, "active_character", ""),
        )
    )

    # Runtime.active_character is the primary source in our config, but this
    # fallback allows a future character.active_character override.
    runtime_section = raw.get("runtime", {}) if isinstance(raw, dict) else {}
    if not active_character:
        active_character = str(runtime_section.get("active_character", ""))

    if not active_character:
        raise CharacterCardError("No active character configured.")

    settings = CharacterManagerSettings(
        active_character=active_character,
        allow_character_switching=bool(character_section.get("allow_character_switching", True)),
    )

    loader = character_loader_from_config(config)
    options = prompt_options_from_config(config)

    return CharacterManager(
        loader=loader,
        settings=settings,
        prompt_options=options,
        logger=logger,
        event_bus=event_bus,
    )


# ---------------------------------------------------------------------------
# Optional smoke test
# ---------------------------------------------------------------------------


if __name__ == "__main__":
    # This smoke test requires a real characters directory and card name.
    # It is intentionally minimal because most dev machines will have different
    # SillyTavern paths.
    print("CharacterManager smoke test requires config startup context.")
    print("Use character_manager_from_config(config) from the main orchestrator.")
