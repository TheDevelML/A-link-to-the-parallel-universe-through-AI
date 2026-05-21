"""
AI Commentator v3.0
profiles/base.py

Purpose:
    Define the base interface for game/app profiles.

Why this exists:
    v3.0 is universal. The core pipeline should not know what a League champion,
    Minecraft inventory, FPS ammo counter, or Geometry Dash attempt is.

    Profiles translate game-specific or app-specific details into the universal
    language used by the core: screen modes, universal game events, intent hints,
    perception prompts, correction vocabularies, and response rules.

Design principle:
    Character != Profile.

    Character controls personality and speaking style.
    Profile controls domain knowledge and screen/game interpretation.

    Example:
        Character: Jinx
        Profile: generic, league, minecraft, fps, horror, desktop, etc.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Protocol
import re

from core.events import Priority, ScreenMode, UniversalGameEvent, UserIntent, enum_value


# ---------------------------------------------------------------------------
# Data models
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ProfileDetectionResult:
    """Result of asking a profile whether it matches the current screen/app."""

    profile_name: str
    confidence: float
    reason: str = ""
    evidence: Dict[str, Any] = field(default_factory=dict)

    @property
    def matched(self) -> bool:
        return self.confidence > 0.0


@dataclass(frozen=True)
class IntentHint:
    """Profile-specific hint for interpreting user speech."""

    intent: UserIntent | str
    priority: Priority = Priority.NORMAL
    confidence: float = 0.5
    reason: str = ""
    needs_fresh_vision: bool = False
    needs_profile_knowledge: bool = False


@dataclass(frozen=True)
class ResponseGuidance:
    """Profile guidance for how the character should respond."""

    should_respond: bool = True
    priority: Priority = Priority.NORMAL
    response_mode: str = "normal"
    needs_fresh_vision: bool = False
    needs_profile_knowledge: bool = False
    allow_banter: bool = True
    max_sentences: int = 2
    reason: str = ""


@dataclass(frozen=True)
class VisualPromptSpec:
    """Instructions a profile can add to the universal VLM prompt."""

    profile_name: str
    extra_instructions: str = ""
    extra_schema_fields: Dict[str, str] = field(default_factory=dict)
    important_regions: Dict[str, str] = field(default_factory=dict)
    event_vocabulary: List[str] = field(default_factory=list)


@dataclass
class ProfileConfig:
    """Loaded profile metadata and settings."""

    name: str
    display_name: str
    description: str = ""
    aliases: List[str] = field(default_factory=list)
    app_hints: List[str] = field(default_factory=list)
    screen_modes: List[str] = field(default_factory=list)
    event_terms: Dict[str, List[str]] = field(default_factory=dict)
    stt_corrections: Dict[str, str] = field(default_factory=dict)
    response_rules: Dict[str, Any] = field(default_factory=dict)
    raw: Dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Profile protocol and base class
# ---------------------------------------------------------------------------


class Profile(Protocol):
    """Protocol that all profile implementations should satisfy."""

    config: ProfileConfig

    @property
    def name(self) -> str: ...

    def detect(self, context: Dict[str, Any]) -> ProfileDetectionResult: ...

    def correct_transcript(self, text: str) -> str: ...

    def classify_intent(self, text: str, context: Dict[str, Any]) -> Optional[IntentHint]: ...

    def visual_prompt_spec(self, context: Dict[str, Any]) -> VisualPromptSpec: ...

    def map_visual_event(self, visual_state: Dict[str, Any]) -> UniversalGameEvent | str: ...

    def response_guidance(self, context: Dict[str, Any]) -> ResponseGuidance: ...


class BaseProfile:
    """
    Default base implementation for profiles.

    Specific profiles can override only the methods they need. The generic
    profile can use this almost directly. A League/FPS/Minecraft profile can add
    stronger detection, richer visual prompts, and domain-specific corrections.
    """

    def __init__(self, config: ProfileConfig) -> None:
        self.config = config
        self._compiled_corrections = _compile_corrections(config.stt_corrections)

    @property
    def name(self) -> str:
        return self.config.name

    @property
    def display_name(self) -> str:
        return self.config.display_name

    # ------------------------------------------------------------------
    # Detection
    # ------------------------------------------------------------------

    def detect(self, context: Dict[str, Any]) -> ProfileDetectionResult:
        """
        Estimate whether this profile matches the current screen/app context.

        The default implementation checks app/game text, captions, visible text,
        and configured aliases/app hints. Specialized profiles can override this.
        """

        haystack = _context_text(context)
        evidence: Dict[str, Any] = {"matched_terms": []}

        terms = list(self.config.aliases) + list(self.config.app_hints) + [self.config.display_name, self.config.name]
        terms = [term for term in terms if term]

        if not terms:
            return ProfileDetectionResult(self.name, confidence=0.0, reason="no detection terms configured")

        matches = []
        for term in terms:
            if term.lower() in haystack:
                matches.append(term)

        evidence["matched_terms"] = matches

        if not matches:
            return ProfileDetectionResult(self.name, confidence=0.0, reason="no profile terms matched", evidence=evidence)

        # Keep this conservative. Auto-detection should prefer generic unless a
        # profile has clear evidence.
        confidence = min(0.95, 0.45 + (0.15 * len(matches)))
        return ProfileDetectionResult(
            self.name,
            confidence=confidence,
            reason="matched configured profile terms",
            evidence=evidence,
        )

    # ------------------------------------------------------------------
    # Speech correction and intent hints
    # ------------------------------------------------------------------

    def correct_transcript(self, text: str) -> str:
        """Apply profile-specific STT corrections."""

        corrected = text
        for pattern, replacement in self._compiled_corrections:
            corrected = pattern.sub(replacement, corrected)
        return _clean_spacing(corrected)

    def classify_intent(self, text: str, context: Dict[str, Any]) -> Optional[IntentHint]:
        """
        Return a profile-specific intent hint, or None to let the universal intent
        classifier decide.

        The base implementation handles only broad universal wording.
        """

        lowered = text.lower().strip()
        if not lowered:
            return None

        if any(phrase in lowered for phrase in ("what do you see", "what's on screen", "look at", "do you see")):
            return IntentHint(
                intent=UserIntent.SCREEN_QUESTION,
                priority=Priority.USEFUL_ADVICE,
                confidence=0.75,
                reason="user asked about visible screen",
                needs_fresh_vision=True,
            )

        if any(phrase in lowered for phrase in ("what should i do", "help me", "any advice", "where should i go")):
            return IntentHint(
                intent=UserIntent.GAMEPLAY_ADVICE,
                priority=Priority.USEFUL_ADVICE,
                confidence=0.65,
                reason="user asked for general advice",
                needs_fresh_vision=True,
                needs_profile_knowledge=True,
            )

        if any(phrase in lowered for phrase in ("stop talking", "be quiet", "mute", "pause commentary", "shut up")):
            return IntentHint(
                intent=UserIntent.STOP_OR_MUTE,
                priority=Priority.SYSTEM_COMMAND,
                confidence=0.9,
                reason="user requested silence or pause",
            )

        return None

    # ------------------------------------------------------------------
    # Visual/perception support
    # ------------------------------------------------------------------

    def visual_prompt_spec(self, context: Dict[str, Any]) -> VisualPromptSpec:
        """
        Return profile-specific additions for the VLM prompt.

        Base profile keeps this generic. Specific games should add region hints,
        event words, or schema fields here.
        """

        return VisualPromptSpec(
            profile_name=self.name,
            extra_instructions=(
                "Use game-agnostic language. Do not assume specific game rules unless visible text "
                "or UI clearly supports it. Prefer uncertainty over guessing."
            ),
            extra_schema_fields={},
            important_regions={},
            event_vocabulary=[],
        )

    def map_visual_event(self, visual_state: Dict[str, Any]) -> UniversalGameEvent | str:
        """
        Map profile-specific visual data to a universal game event.

        The base implementation trusts the universal notable_event field when it
        exists and otherwise returns NONE.
        """

        raw_event = str(visual_state.get("notable_event", "") or "").strip().lower()
        if not raw_event:
            return UniversalGameEvent.NONE

        for event in UniversalGameEvent:
            if raw_event == event.value:
                return event

        return raw_event

    # ------------------------------------------------------------------
    # Response guidance
    # ------------------------------------------------------------------

    def response_guidance(self, context: Dict[str, Any]) -> ResponseGuidance:
        """
        Tell the decision engine how this profile thinks the assistant should act.

        The base rules are universal and conservative.
        """

        screen_mode = str(context.get("screen_mode", "unknown"))
        last_intent = str(context.get("last_user_intent", "unknown"))
        notable_event = str(context.get("notable_event", UniversalGameEvent.NONE.value))
        visual_is_fresh = bool(context.get("visual_is_fresh", False))
        tts_is_speaking = bool(context.get("tts_is_speaking", False))

        if last_intent == UserIntent.STOP_OR_MUTE.value:
            return ResponseGuidance(
                should_respond=False,
                priority=Priority.SYSTEM_COMMAND,
                response_mode="system_command",
                reason="user requested silence",
            )

        if notable_event in (UniversalGameEvent.PLAYER_DEATH.value, UniversalGameEvent.DEFEAT.value):
            return ResponseGuidance(
                should_respond=True,
                priority=Priority.URGENT,
                response_mode="reaction",
                needs_fresh_vision=not visual_is_fresh,
                allow_banter=True,
                max_sentences=1,
                reason="major negative event detected",
            )

        if notable_event in (UniversalGameEvent.PLAYER_SUCCESS.value, UniversalGameEvent.VICTORY.value):
            return ResponseGuidance(
                should_respond=True,
                priority=Priority.URGENT,
                response_mode="reaction",
                needs_fresh_vision=False,
                allow_banter=True,
                max_sentences=1,
                reason="major positive event detected",
            )

        if last_intent in (UserIntent.SCREEN_QUESTION.value, UserIntent.GAMEPLAY_ADVICE.value, UserIntent.BUILD_OR_STRATEGY_ADVICE.value):
            return ResponseGuidance(
                should_respond=True,
                priority=Priority.USEFUL_ADVICE,
                response_mode="advice",
                needs_fresh_vision=not visual_is_fresh,
                needs_profile_knowledge=True,
                allow_banter=False,
                max_sentences=2,
                reason="user asked for help or screen interpretation",
            )

        if screen_mode == ScreenMode.ACTIVE_GAMEPLAY.value:
            return ResponseGuidance(
                should_respond=not tts_is_speaking,
                priority=Priority.NORMAL,
                response_mode="active_gameplay",
                needs_fresh_vision=False,
                allow_banter=False,
                max_sentences=1,
                reason="active gameplay should stay concise",
            )

        return ResponseGuidance(
            should_respond=True,
            priority=Priority.NORMAL,
            response_mode="normal",
            needs_fresh_vision=False,
            allow_banter=True,
            max_sentences=2,
            reason="default profile response guidance",
        )

    # ------------------------------------------------------------------
    # Prompt helpers
    # ------------------------------------------------------------------

    def domain_context_block(self, context: Dict[str, Any]) -> str:
        """
        Return a compact text block that can be included in LLM prompts.

        This should never override the character card. It only explains the
        profile/domain context.
        """

        if self.config.description:
            return f"Active profile: {self.config.display_name}. {self.config.description}"
        return f"Active profile: {self.config.display_name}. Use universal screen/game awareness."


# ---------------------------------------------------------------------------
# Config loading helpers
# ---------------------------------------------------------------------------


def profile_config_from_dict(raw: Dict[str, Any]) -> ProfileConfig:
    """Build a ProfileConfig from a parsed YAML/JSON dictionary."""

    name = str(raw.get("name", "generic")).strip() or "generic"
    display_name = str(raw.get("display_name", name)).strip() or name

    return ProfileConfig(
        name=name,
        display_name=display_name,
        description=str(raw.get("description", "")),
        aliases=_string_list(raw.get("aliases", [])),
        app_hints=_string_list(raw.get("app_hints", [])),
        screen_modes=_string_list(raw.get("screen_modes", [])),
        event_terms=_string_list_dict(raw.get("event_terms", {})),
        stt_corrections=_string_dict(raw.get("stt_corrections", {})),
        response_rules=dict(raw.get("response_rules", {}) or {}),
        raw=raw,
    )


def load_profile_config(path: str | Path) -> ProfileConfig:
    """Load a profile YAML/JSON file into ProfileConfig."""

    profile_path = Path(path).expanduser().resolve()
    if not profile_path.exists():
        raise FileNotFoundError(f"Profile config not found: {profile_path}")

    suffix = profile_path.suffix.lower()
    if suffix in (".yaml", ".yml"):
        try:
            import yaml  # type: ignore
        except ImportError as exc:
            raise RuntimeError("Profile YAML requires PyYAML. Install with: pip install pyyaml") from exc
        with profile_path.open("r", encoding="utf-8") as file:
            raw = yaml.safe_load(file) or {}
    elif suffix == ".json":
        import json
        with profile_path.open("r", encoding="utf-8") as file:
            raw = json.load(file)
    else:
        raise ValueError(f"Unsupported profile config type: {profile_path.suffix}")

    if not isinstance(raw, dict):
        raise ValueError(f"Profile config must be an object/mapping: {profile_path}")

    return profile_config_from_dict(raw)


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _context_text(context: Dict[str, Any]) -> str:
    parts: List[str] = []

    for key in (
        "visible_app_or_game",
        "screen_mode",
        "visual_caption",
        "short_caption",
        "activity",
        "player_state",
        "notable_event",
        "last_user_text",
    ):
        value = context.get(key)
        if value:
            parts.append(str(value))

    visible_text = context.get("visible_text")
    if isinstance(visible_text, list):
        parts.extend(str(item) for item in visible_text)
    elif visible_text:
        parts.append(str(visible_text))

    # RuntimeState now carries visual_context/profile_fields/raw_visual. Include
    # nested text so profile detection and event mapping can use salvaged VLM
    # details instead of only the flattened universal fields.
    for nested_key in ("visual_context", "latest_visual_state", "profile_fields", "raw", "raw_visual"):
        nested = context.get(nested_key)
        if isinstance(nested, dict):
            parts.extend(_flatten_text_values(nested, limit=80))
        elif nested:
            parts.append(str(nested))

    recent_game_events = context.get("recent_game_events")
    if isinstance(recent_game_events, list):
        for event in recent_game_events[-5:]:
            parts.append(str(event))

    return "\n".join(parts).lower()


def _flatten_text_values(value: Any, limit: int = 80) -> List[str]:
    parts: List[str] = []
    stack: List[Any] = [value]
    while stack and len(parts) < limit:
        item = stack.pop()
        if isinstance(item, dict):
            stack.extend(item.values())
        elif isinstance(item, (list, tuple, set)):
            stack.extend(item)
        elif item not in (None, ""):
            parts.append(str(item))
    return parts


def _compile_corrections(corrections: Dict[str, str]) -> List[tuple[re.Pattern[str], str]]:
    compiled: List[tuple[re.Pattern[str], str]] = []
    for wrong, right in corrections.items():
        wrong_text = str(wrong).strip()
        right_text = str(right)
        if not wrong_text:
            continue
        pattern = re.compile(rf"\b{re.escape(wrong_text)}\b", flags=re.IGNORECASE)
        compiled.append((pattern, right_text))
    return compiled


def _clean_spacing(text: str) -> str:
    text = re.sub(r"\s+", " ", text).strip()
    text = re.sub(r"\s+([,.!?;:])", r"\1", text)
    return text


def _string_list(value: Any) -> List[str]:
    if value is None:
        return []
    if isinstance(value, list):
        return [str(item) for item in value if str(item).strip()]
    return [str(value)] if str(value).strip() else []


def _string_dict(value: Any) -> Dict[str, str]:
    if not isinstance(value, dict):
        return {}
    return {str(key): str(item) for key, item in value.items()}


def _string_list_dict(value: Any) -> Dict[str, List[str]]:
    if not isinstance(value, dict):
        return {}
    return {str(key): _string_list(item) for key, item in value.items()}


# ---------------------------------------------------------------------------
# Optional smoke test
# ---------------------------------------------------------------------------


if __name__ == "__main__":
    cfg = ProfileConfig(
        name="generic",
        display_name="Generic",
        description="Universal fallback profile.",
        aliases=["game", "application"],
        stt_corrections={"what's onscreen": "what's on screen"},
    )
    profile = BaseProfile(cfg)
    context = {
        "visible_app_or_game": "Unknown Game",
        "visual_caption": "A game menu is visible.",
        "last_user_text": "Jinx, what's onscreen?",
    }
    print(profile.detect(context))
    print(profile.correct_transcript("Jinx, what's onscreen?"))
    print(profile.classify_intent("what do you see", context))
    print(profile.visual_prompt_spec(context))
    print(profile.response_guidance(context))
