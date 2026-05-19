"""
AI Commentator v3.0
perception/visual_schema.py

Purpose:
    Define the structured visual state format expected from the VLM.

Why this exists:
    v2.x relied too much on freeform captions. Freeform captions are useful for
    humans, but they are unreliable as machine input. v3.0 uses structured visual
    state first, with a short caption as only one field.

Core idea:
    The VLM should return universal fields that work across any game/app, plus
    optional profile-specific fields supplied by the active profile.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional
import json
import re

from core.events import Confidence, Priority, ScreenMode, UniversalGameEvent, enum_value


@dataclass(frozen=True)
class VisualStateResult:
    """Normalized visual result produced by perception/VLM."""

    visible_app_or_game: str = "unknown"
    screen_mode: str = ScreenMode.UNKNOWN.value
    activity: str = "unknown"
    visible_text: List[str] = field(default_factory=list)
    player_state: str = "unknown"
    notable_event: str = UniversalGameEvent.NONE.value
    urgency: int = int(Priority.NORMAL)
    confidence: str = Confidence.UNKNOWN.value
    short_caption: str = ""
    profile_fields: Dict[str, Any] = field(default_factory=dict)
    raw: Dict[str, Any] = field(default_factory=dict)
    parse_warnings: List[str] = field(default_factory=list)

    def to_payload(self) -> Dict[str, Any]:
        """Payload suitable for VISUAL_STATE_UPDATED events."""
        payload = {
            "visible_app_or_game": self.visible_app_or_game,
            "screen_mode": self.screen_mode,
            "activity": self.activity,
            "visible_text": list(self.visible_text),
            "player_state": self.player_state,
            "notable_event": self.notable_event,
            "urgency": self.urgency,
            "short_caption": self.short_caption,
            "profile_fields": dict(self.profile_fields),
            "parse_warnings": list(self.parse_warnings),
        }
        payload.update(self.profile_fields)
        return payload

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
            "profile_fields": dict(self.profile_fields),
            "raw": dict(self.raw),
            "parse_warnings": list(self.parse_warnings),
        }


# ---------------------------------------------------------------------------
# Prompt construction
# ---------------------------------------------------------------------------


UNIVERSAL_VISUAL_SCHEMA: Dict[str, str] = {
    "visible_app_or_game": "Visible app/game title if known from screen text/UI; otherwise 'unknown'.",
    "screen_mode": "One of the universal screen modes: unknown, desktop, launcher, main_menu, lobby, loading, active_gameplay, pause_menu, settings, inventory_or_shop, dialogue_or_cutscene, death_or_failure, victory_or_success, post_game.",
    "activity": "Brief factual description of the current activity, such as menu navigation, combat, exploration, dialogue, loading, desktop use, or unknown.",
    "visible_text": "Array of important readable text visible on screen. Keep short and exact when possible.",
    "player_state": "Universal player state such as safe, in_danger, low_health, dead, winning, losing, browsing_menu, unknown.",
    "notable_event": "One universal event category: none, player_success, player_failure, player_death, danger_or_damage, low_resource, objective_progress, new_item_or_reward, menu_or_inventory_opened, loading_or_matchmaking, dialogue_or_story, level_or_area_transition, victory, defeat, unknown_notable_change.",
    "urgency": "Integer 0-5 where 0 means ignore, 1 idle, 2 normal, 3 useful/advice, 4 urgent, 5 system-level.",
    "confidence": "unknown, low, medium, high, or confirmed.",
    "short_caption": "One short factual sentence describing the screen. No speculation.",
}


def build_visual_prompt(profile_spec: Optional[Any] = None, context: Optional[Dict[str, Any]] = None) -> str:
    """
    Build a VLM instruction prompt for universal structured visual output.

    profile_spec is expected to look like profiles.base.VisualPromptSpec but is
    typed loosely to avoid import cycles.
    """

    context = context or {}
    schema = dict(UNIVERSAL_VISUAL_SCHEMA)
    extra_instructions = ""
    important_regions: Dict[str, str] = {}
    event_vocabulary: List[str] = []

    if profile_spec is not None:
        extra_fields = getattr(profile_spec, "extra_schema_fields", {}) or {}
        if isinstance(extra_fields, dict):
            schema.update({str(key): str(value) for key, value in extra_fields.items()})

        extra_instructions = str(getattr(profile_spec, "extra_instructions", "") or "")

        regions = getattr(profile_spec, "important_regions", {}) or {}
        if isinstance(regions, dict):
            important_regions = {str(key): str(value) for key, value in regions.items()}

        vocab = getattr(profile_spec, "event_vocabulary", []) or []
        if isinstance(vocab, list):
            event_vocabulary = [str(item) for item in vocab]

    schema_lines = [f'  "{key}": {json.dumps(description)}' for key, description in schema.items()]

    prompt_parts = [
        "You are the visual perception module for a universal real-time AI screen companion.",
        "Analyze the image and return ONLY valid JSON. Do not wrap it in markdown. Do not add commentary outside the JSON.",
        "Use visible evidence only. If unsure, use 'unknown' or low confidence. Do not invent game mechanics, names, goals, characters, or events.",
        "Prefer structured facts over prose.",
        "",
        "Return a JSON object with these fields:",
        "{\n" + ",\n".join(schema_lines) + "\n}",
        "",
        "Universal screen modes: unknown, desktop, launcher, main_menu, lobby, loading, active_gameplay, pause_menu, settings, inventory_or_shop, dialogue_or_cutscene, death_or_failure, victory_or_success, post_game.",
        "Universal event categories: none, player_success, player_failure, player_death, danger_or_damage, low_resource, objective_progress, new_item_or_reward, menu_or_inventory_opened, loading_or_matchmaking, dialogue_or_story, level_or_area_transition, victory, defeat, unknown_notable_change.",
        "Confidence values: unknown, low, medium, high, confirmed.",
    ]

    if important_regions:
        prompt_parts.append("\nImportant screen regions for this profile:")
        for name, description in important_regions.items():
            prompt_parts.append(f"- {name}: {description}")

    if event_vocabulary:
        prompt_parts.append("\nUseful event vocabulary for this profile:")
        prompt_parts.append(", ".join(event_vocabulary[:80]))

    if extra_instructions.strip():
        prompt_parts.append("\nProfile-specific instructions:")
        prompt_parts.append(extra_instructions.strip())

    if context:
        active_profile = context.get("active_profile") or context.get("profile")
        if active_profile:
            prompt_parts.append(f"\nActive profile: {active_profile}")

    prompt_parts.append(
        "\nRemember: output JSON only. The short_caption must be one short factual sentence."
    )

    return "\n".join(prompt_parts)


# ---------------------------------------------------------------------------
# Parsing and normalization
# ---------------------------------------------------------------------------


def parse_visual_response(text: str, profile_field_names: Optional[List[str]] = None) -> VisualStateResult:
    """Parse VLM text into a normalized VisualStateResult."""

    warnings: List[str] = []
    raw: Dict[str, Any]

    try:
        raw = extract_json_object(text)
    except Exception as error:
        warnings.append(f"json_parse_failed: {error}")
        return fallback_visual_result(text, warnings=warnings)

    profile_field_names = profile_field_names or []
    normalized = normalize_visual_dict(raw, profile_field_names=profile_field_names, warnings=warnings)
    return normalized


def extract_json_object(text: str) -> Dict[str, Any]:
    """
    Extract the first valid JSON object from a model response.

    Handles clean JSON and common cases where a model accidentally adds text
    before/after the object.
    """

    cleaned = str(text or "").strip()
    cleaned = _strip_markdown_fence(cleaned)

    try:
        obj = json.loads(cleaned)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass

    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise ValueError("No JSON object braces found")

    candidate = cleaned[start : end + 1]
    obj = json.loads(candidate)
    if not isinstance(obj, dict):
        raise ValueError("Parsed JSON is not an object")
    return obj


def normalize_visual_dict(
    raw: Dict[str, Any],
    profile_field_names: Optional[List[str]] = None,
    warnings: Optional[List[str]] = None,
) -> VisualStateResult:
    warnings = warnings or []
    profile_field_names = profile_field_names or []

    visible_app_or_game = _clean_string(raw.get("visible_app_or_game"), default="unknown")
    screen_mode = normalize_screen_mode(raw.get("screen_mode"), warnings)
    activity = _clean_string(raw.get("activity"), default="unknown")
    visible_text = normalize_visible_text(raw.get("visible_text"), warnings)
    player_state = _clean_string(raw.get("player_state"), default="unknown")
    notable_event = normalize_event(raw.get("notable_event"), warnings)
    urgency = normalize_urgency(raw.get("urgency"), warnings)
    confidence = normalize_confidence(raw.get("confidence"), warnings)
    short_caption = _clean_string(raw.get("short_caption"), default="")

    if not short_caption:
        short_caption = build_fallback_caption(
            visible_app_or_game=visible_app_or_game,
            screen_mode=screen_mode,
            activity=activity,
            visible_text=visible_text,
        )
        warnings.append("short_caption_missing_generated_fallback")

    universal_keys = set(UNIVERSAL_VISUAL_SCHEMA.keys())
    profile_fields: Dict[str, Any] = {}

    for key, value in raw.items():
        if key in universal_keys:
            continue
        if profile_field_names and key not in profile_field_names:
            # Keep unknown extra fields anyway, but they remain profile_fields.
            pass
        profile_fields[str(key)] = value

    return VisualStateResult(
        visible_app_or_game=visible_app_or_game,
        screen_mode=screen_mode,
        activity=activity,
        visible_text=visible_text,
        player_state=player_state,
        notable_event=notable_event,
        urgency=urgency,
        confidence=confidence,
        short_caption=short_caption,
        profile_fields=profile_fields,
        raw=raw,
        parse_warnings=warnings,
    )


def fallback_visual_result(text: str, warnings: Optional[List[str]] = None) -> VisualStateResult:
    """Return a cautious visual result when parsing fails."""

    short = str(text or "").strip().replace("\n", " ")
    short = re.sub(r"\s+", " ", short)
    if len(short) > 220:
        short = short[:217] + "..."

    return VisualStateResult(
        visible_app_or_game="unknown",
        screen_mode=ScreenMode.UNKNOWN.value,
        activity="unknown",
        visible_text=[],
        player_state="unknown",
        notable_event=UniversalGameEvent.NONE.value,
        urgency=int(Priority.NORMAL),
        confidence=Confidence.LOW.value,
        short_caption=short or "The screen could not be parsed reliably.",
        profile_fields={},
        raw={"raw_text": text},
        parse_warnings=warnings or [],
    )


# ---------------------------------------------------------------------------
# Field normalization
# ---------------------------------------------------------------------------


def normalize_screen_mode(value: Any, warnings: List[str]) -> str:
    normalized = _normalize_token(value)
    valid = {mode.value for mode in ScreenMode}
    if normalized in valid:
        return normalized
    warnings.append(f"invalid_screen_mode:{value}")
    return ScreenMode.UNKNOWN.value


def normalize_event(value: Any, warnings: List[str]) -> str:
    normalized = _normalize_token(value)
    valid = {event.value for event in UniversalGameEvent}
    if normalized in valid:
        return normalized
    warnings.append(f"invalid_notable_event:{value}")
    return UniversalGameEvent.NONE.value


def normalize_confidence(value: Any, warnings: List[str]) -> str:
    normalized = _normalize_token(value)
    valid = {confidence.value for confidence in Confidence}
    if normalized in valid:
        return normalized
    warnings.append(f"invalid_confidence:{value}")
    return Confidence.UNKNOWN.value


def normalize_urgency(value: Any, warnings: List[str]) -> int:
    try:
        urgency = int(value)
    except (TypeError, ValueError):
        warnings.append(f"invalid_urgency:{value}")
        return int(Priority.NORMAL)
    return max(0, min(5, urgency))


def normalize_visible_text(value: Any, warnings: List[str]) -> List[str]:
    if value is None:
        return []
    if isinstance(value, list):
        return [_clean_string(item) for item in value if _clean_string(item)]
    if isinstance(value, str):
        if not value.strip():
            return []
        return [value.strip()]
    warnings.append(f"invalid_visible_text_type:{type(value).__name__}")
    return [str(value)]


def build_fallback_caption(
    visible_app_or_game: str,
    screen_mode: str,
    activity: str,
    visible_text: List[str],
) -> str:
    app = visible_app_or_game if visible_app_or_game != "unknown" else "an unknown app or game"
    mode = screen_mode.replace("_", " ") if screen_mode != "unknown" else "an unknown screen"
    if visible_text:
        return f"The screen shows {app} in {mode}, with visible text: {visible_text[0]}."
    if activity and activity != "unknown":
        return f"The screen shows {app} in {mode}, with activity: {activity}."
    return f"The screen shows {app} in {mode}."


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _clean_string(value: Any, default: str = "") -> str:
    if value is None:
        return default
    text = str(enum_value(value)).strip()
    text = re.sub(r"\s+", " ", text)
    return text or default


def _normalize_token(value: Any) -> str:
    text = _clean_string(value, default="unknown").lower()
    text = text.replace(" ", "_").replace("-", "_")
    text = re.sub(r"[^a-z0-9_]+", "", text)
    return text or "unknown"


def _strip_markdown_fence(text: str) -> str:
    stripped = text.strip()
    if stripped.startswith("```"):
        stripped = re.sub(r"^```(?:json)?\s*", "", stripped, flags=re.IGNORECASE)
        stripped = re.sub(r"\s*```$", "", stripped)
    return stripped.strip()


# ---------------------------------------------------------------------------
# Optional smoke test
# ---------------------------------------------------------------------------


if __name__ == "__main__":
    sample = """
    ```json
    {
      "visible_app_or_game": "Unknown Game",
      "screen_mode": "active_gameplay",
      "activity": "exploration",
      "visible_text": ["Checkpoint"],
      "player_state": "safe",
      "notable_event": "objective_progress",
      "urgency": 3,
      "confidence": "medium",
      "short_caption": "The player appears to be exploring near a checkpoint."
    }
    ```
    """

    parsed = parse_visual_response(sample)
    print(parsed.to_dict())
    print("\n--- PROMPT ---\n")
    print(build_visual_prompt())
