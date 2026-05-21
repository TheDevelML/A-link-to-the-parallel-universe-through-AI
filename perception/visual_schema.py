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
import ast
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


def visual_state_json_schema(extra_schema_fields: Optional[Dict[str, str]] = None) -> Dict[str, Any]:
    """
    JSON schema used with providers that support structured outputs.

    The prompt still includes the schema text because some OpenAI-compatible
    services ignore response_format, but when the service honors it this greatly
    reduces malformed JSON and parser fallback events.
    """

    properties: Dict[str, Any] = {
        "visible_app_or_game": {"type": "string"},
        "screen_mode": {
            "type": "string",
            "enum": [
                "unknown",
                "desktop",
                "launcher",
                "main_menu",
                "lobby",
                "loading",
                "active_gameplay",
                "pause_menu",
                "settings",
                "inventory_or_shop",
                "dialogue_or_cutscene",
                "death_or_failure",
                "victory_or_success",
                "post_game",
            ],
        },
        "activity": {"type": "string"},
        "visible_text": {"type": "array", "items": {"type": "string"}},
        "player_state": {"type": "string"},
        "notable_event": {
            "type": "string",
            "enum": [
                "none",
                "player_success",
                "player_failure",
                "player_death",
                "danger_or_damage",
                "low_resource",
                "objective_progress",
                "new_item_or_reward",
                "menu_or_inventory_opened",
                "loading_or_matchmaking",
                "dialogue_or_story",
                "level_or_area_transition",
                "victory",
                "defeat",
                "unknown_notable_change",
            ],
        },
        "urgency": {"type": "integer", "minimum": 0, "maximum": 5},
        "confidence": {"type": "string", "enum": ["unknown", "low", "medium", "high", "confirmed"]},
        "short_caption": {"type": "string"},
        "scene_details": {"type": "array", "items": {"type": "string"}},
        "ui_elements": {"type": "array", "items": {"type": "string"}},
        "important_objects": {"type": "array", "items": {"type": "string"}},
        "uncertainties": {"type": "array", "items": {"type": "string"}},
        "actionable_context": {"type": "string"},
    }

    for key in (extra_schema_fields or {}).keys():
        properties.setdefault(str(key), {"type": ["string", "boolean", "number", "array", "object", "null"]})

    return {
        "type": "object",
        "properties": properties,
        "required": [
            "visible_app_or_game",
            "screen_mode",
            "activity",
            "visible_text",
            "player_state",
            "notable_event",
            "urgency",
            "confidence",
            "short_caption",
        ],
        "additionalProperties": True,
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

    prompt_parts.append("\nAdditional detail fields:")
    prompt_parts.append("You may include extra JSON keys beyond the required schema when useful. These become profile_fields for the LLM.")
    prompt_parts.append("Recommended extra keys for game/commentary use:")
    prompt_parts.append("- scene_details: array of short factual observations about important visible state.")
    prompt_parts.append("- ui_elements: array of notable UI elements visible, such as shop, scoreboard, minimap, health, inventory, quest/objective text, chat, lobby controls, or menus.")
    prompt_parts.append("- important_objects: array of important visible objects, characters, enemies, allies, objectives, items, buttons, or hazards.")
    prompt_parts.append("- uncertainties: array of details that are unclear or too small to read.")
    prompt_parts.append("- actionable_context: one short sentence about what the screen state implies for a live companion. Do not give strategy unless visible evidence supports it.")
    prompt_parts.append("If the active profile is a specific game, include game-specific extra fields when visible. For League of Legends, useful extra fields include lane_or_area, champion_or_role_guess, combat_state, shop_open, scoreboard_open, player_health_state, objective_context, minimap_context, and death_or_respawn_state.")

    if extra_instructions.strip():
        prompt_parts.append("\nProfile-specific instructions:")
        prompt_parts.append(extra_instructions.strip())

    if context:
        active_profile = context.get("active_profile") or context.get("profile")
        if active_profile:
            prompt_parts.append(f"\nActive profile: {active_profile}")

    prompt_parts.append(
        "\nRemember: output JSON only. The short_caption must be one short factual sentence. Include extra detail fields when they help the downstream character understand the screen."
    )

    return "\n".join(prompt_parts)


# ---------------------------------------------------------------------------
# Parsing and normalization
# ---------------------------------------------------------------------------


def parse_visual_response(text: str, profile_field_names: Optional[List[str]] = None) -> VisualStateResult:
    """Parse VLM text into a normalized VisualStateResult.

    The VLM is useful even when it violates strict JSON. In live gameplay,
    returning "unknown" because of one malformed comma is worse than recovering
    obvious fields. This parser therefore tries strict JSON first, repaired JSON
    second, Python-literal style dictionaries third, and finally regex salvage.
    """

    warnings: List[str] = []
    raw: Dict[str, Any]

    try:
        raw = extract_json_object(text)
    except Exception as error:
        warnings.append(f"json_parse_failed: {error}")
        salvaged = salvage_visual_fields(text)
        if salvaged:
            warnings.append("salvaged_fields_from_malformed_vlm_response")
            profile_field_names = profile_field_names or []
            return normalize_visual_dict(salvaged, profile_field_names=profile_field_names, warnings=warnings)
        return fallback_visual_result(text, warnings=warnings)

    profile_field_names = profile_field_names or []
    normalized = normalize_visual_dict(raw, profile_field_names=profile_field_names, warnings=warnings)
    return normalized


def extract_json_object(text: str) -> Dict[str, Any]:
    """
    Extract the first valid JSON object from a model response.

    Handles clean JSON, markdown fences, extra text, trailing commas, smart
    quotes, and Python-literal-ish dicts that local models sometimes emit.
    """

    cleaned = normalize_jsonish_text(str(text or ""))
    if not cleaned:
        raise ValueError("Empty response")

    # Strict parse of the whole response.
    try:
        obj = json.loads(cleaned)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass

    # Extract balanced JSON-looking object candidates instead of using the last
    # brace blindly. This prevents extra braces in explanations from poisoning
    # the main object.
    candidates = list(_balanced_json_candidates(cleaned))
    if not candidates:
        raise ValueError("No JSON object braces found")

    errors: List[str] = []
    for candidate in candidates:
        repaired = repair_json_candidate(candidate)
        for attempt in (candidate, repaired):
            try:
                obj = json.loads(attempt)
                if isinstance(obj, dict):
                    return obj
            except Exception as error:
                errors.append(str(error))

        # Some small local models output Python-style dicts with single quotes.
        try:
            obj = ast.literal_eval(repaired)
            if isinstance(obj, dict):
                return obj
        except Exception as error:
            errors.append(str(error))

    raise ValueError("; ".join(errors[-3:]) or "No candidate parsed as JSON object")


def normalize_jsonish_text(text: str) -> str:
    cleaned = str(text or "").strip()
    cleaned = _strip_markdown_fence(cleaned)
    cleaned = cleaned.replace("\ufeff", "").replace("\u200b", "")
    cleaned = cleaned.replace("“", '"').replace("”", '"').replace("’", "'").replace("‘", "'")
    return cleaned.strip()


def repair_json_candidate(candidate: str) -> str:
    repaired = normalize_jsonish_text(candidate)
    # Remove JavaScript/Python comments that occasionally leak into model output.
    repaired = re.sub(r"(?m)^\s*//.*$", "", repaired)
    repaired = re.sub(r"(?m)#.*$", "", repaired)
    # Remove trailing commas before object/array endings.
    repaired = re.sub(r",\s*([}\]])", r"\1", repaired)
    # Convert True/False/None if the model used Python spellings.
    repaired = re.sub(r"\bTrue\b", "true", repaired)
    repaired = re.sub(r"\bFalse\b", "false", repaired)
    repaired = re.sub(r"\bNone\b", "null", repaired)
    return repaired


def _balanced_json_candidates(text: str) -> Iterable[str]:
    depth = 0
    start = -1
    in_string = False
    escape = False

    for index, char in enumerate(text):
        if in_string:
            if escape:
                escape = False
            elif char == "\\":
                escape = True
            elif char == '"':
                in_string = False
            continue

        if char == '"':
            in_string = True
            continue

        if char == "{":
            if depth == 0:
                start = index
            depth += 1
        elif char == "}":
            if depth > 0:
                depth -= 1
                if depth == 0 and start >= 0:
                    yield text[start : index + 1]
                    start = -1


def salvage_visual_fields(text: str) -> Dict[str, Any]:
    """Recover useful visual fields from malformed VLM output."""

    cleaned = normalize_jsonish_text(text)
    if not cleaned:
        return {}

    raw: Dict[str, Any] = {}

    # Try to recover quoted scalar fields.
    scalar_keys = [
        "visible_app_or_game",
        "screen_mode",
        "activity",
        "player_state",
        "notable_event",
        "confidence",
        "short_caption",
        "league_phase",
        "player_champion",
        "role_or_lane",
        "kda_or_score",
        "health_mana_state",
        "shop_open",
        "scoreboard_open",
        "objective_focus",
        "fight_state",
        "map_pressure",
        "immediate_advice_hint",
        "combat_state",
        "lane_or_area",
        "champion_or_role_guess",
        "player_health_state",
        "objective_context",
        "minimap_context",
        "death_or_respawn_state",
        "actionable_context",
    ]

    for key in scalar_keys:
        value = _regex_field_value(cleaned, key)
        if value:
            raw[key] = value

    urgency = _regex_field_value(cleaned, "urgency")
    if urgency:
        raw["urgency"] = urgency

    # Try arrays such as visible_text / scene_details.
    for key in ("visible_text", "scene_details", "ui_elements", "important_objects", "uncertainties"):
        items = _regex_array_values(cleaned, key)
        if items:
            raw[key] = items

    # If JSON fields were impossible to recover, infer broad state from text.
    haystack = cleaned.lower()
    if "visible_app_or_game" not in raw:
        if any(term in haystack for term in ("league of legends", "summoner", "baron", "dragon", "minions", "champion", "runes")):
            raw["visible_app_or_game"] = "League of Legends"

    if "screen_mode" not in raw:
        raw["screen_mode"] = infer_screen_mode_from_text(haystack)

    if "notable_event" not in raw:
        raw["notable_event"] = infer_event_from_text(haystack)

    if "confidence" not in raw and raw:
        raw["confidence"] = "medium"

    if "short_caption" not in raw and raw:
        compact = re.sub(r"\s+", " ", cleaned).strip()
        raw["short_caption"] = compact[:220]

    return raw


def _regex_field_value(text: str, key: str) -> str:
    pattern = rf'["\']?{re.escape(key)}["\']?\s*:\s*(?P<value>"[^"]*"|\'[^\']*\'|true|false|null|-?\d+(?:\.\d+)?|[^,\n}}]+)'
    match = re.search(pattern, text, flags=re.IGNORECASE)
    if not match:
        return ""
    value = match.group("value").strip().strip(",")
    if (value.startswith('"') and value.endswith('"')) or (value.startswith("'") and value.endswith("'")):
        value = value[1:-1]
    return value.strip()


def _regex_array_values(text: str, key: str) -> List[str]:
    pattern = rf'["\']?{re.escape(key)}["\']?\s*:\s*\[(?P<body>.*?)\]'
    match = re.search(pattern, text, flags=re.IGNORECASE | re.DOTALL)
    if not match:
        return []
    body = match.group("body")
    quoted = re.findall(r'"([^"]+)"|\'([^\']+)\'', body)
    items = [(a or b).strip() for a, b in quoted if (a or b).strip()]
    if items:
        return items[:20]
    # Fallback for bare comma-separated values.
    return [item.strip(" ,") for item in body.split(",") if item.strip(" ,")][:20]


def infer_screen_mode_from_text(text: str) -> str:
    haystack = str(text or "").lower()
    checks = [
        (ScreenMode.INVENTORY_OR_SHOP.value, ("shop", "recommended", "all items", "item sets", "purchase")),
        (ScreenMode.DEATH_OR_FAILURE.value, ("you have been slain", "death recap", "respawning", "dead")),
        (ScreenMode.VICTORY_OR_SUCCESS.value, ("victory", "nexus destroyed")),
        (ScreenMode.POST_GAME.value, ("honor a teammate", "damage dealt", "post-game", "continue")),
        (ScreenMode.LOBBY.value, ("champion select", "pick", "ban", "runes", "summoner spells")),
        (ScreenMode.LOADING.value, ("loading", "waiting for players", "summoner's rift", "howling abyss")),
        (ScreenMode.LAUNCHER.value, ("riot client", "play", "collection", "loot", "store")),
        (ScreenMode.ACTIVE_GAMEPLAY.value, ("league of legends", "minions", "dragon", "baron", "turret", "ability", "mana", "health", "minimap")),
    ]
    for mode, terms in checks:
        if any(term in haystack for term in terms):
            return mode
    return ScreenMode.UNKNOWN.value


def infer_event_from_text(text: str) -> str:
    haystack = str(text or "").lower()
    if any(term in haystack for term in ("you have been slain", "death recap", "respawning")):
        return UniversalGameEvent.PLAYER_DEATH.value
    if "defeat" in haystack:
        return UniversalGameEvent.DEFEAT.value
    if "victory" in haystack:
        return UniversalGameEvent.VICTORY.value
    if any(term in haystack for term in ("you have slain an enemy", "enemy slain", "double kill", "triple kill", "quadra kill", "penta kill", "ace", "shutdown")):
        return UniversalGameEvent.PLAYER_SUCCESS.value
    if any(term in haystack for term in ("dragon", "baron", "rift herald", "elder dragon", "inhibitor", "turret destroyed")):
        return UniversalGameEvent.OBJECTIVE_PROGRESS.value
    if any(term in haystack for term in ("low health", "not enough mana", "under attack", "retreat", "danger")):
        return UniversalGameEvent.DANGER_OR_DAMAGE.value
    if any(term in haystack for term in ("shop", "recommended", "all items", "item sets", "scoreboard")):
        return UniversalGameEvent.MENU_OR_INVENTORY_OPENED.value
    return UniversalGameEvent.NONE.value


# ---------------------------------------------------------------------------
# Field normalization
# ---------------------------------------------------------------------------




def normalize_visual_dict(
    raw: Dict[str, Any],
    profile_field_names: Optional[List[str]] = None,
    warnings: Optional[List[str]] = None,
) -> VisualStateResult:
    """Normalize a parsed or salvaged VLM dictionary into VisualStateResult.

    This function intentionally keeps unknown extra keys in profile_fields so the
    LLM/profile layer can still use rich details such as League lane state,
    champion guesses, shop status, visible UI, uncertainties, etc.
    """

    warnings = warnings or []
    profile_field_names = profile_field_names or []

    raw = raw if isinstance(raw, dict) else {"raw_text": str(raw)}

    visible_app_or_game = _clean_string(raw.get("visible_app_or_game"), default="unknown")
    screen_mode = normalize_screen_mode(raw.get("screen_mode"), warnings)
    activity = _clean_string(raw.get("activity"), default="unknown")
    visible_text = normalize_visible_text(raw.get("visible_text"), warnings)
    player_state = _clean_string(raw.get("player_state"), default="unknown")
    notable_event = normalize_event(raw.get("notable_event"), warnings)
    urgency = normalize_urgency(raw.get("urgency"), warnings)
    confidence = normalize_confidence(raw.get("confidence"), warnings)
    short_caption = _clean_string(raw.get("short_caption"), default="")

    # Some models put structured info in fields with slightly different names.
    if visible_app_or_game == "unknown":
        visible_app_or_game = _clean_string(
            raw.get("app") or raw.get("game") or raw.get("application") or raw.get("game_title"),
            default="unknown",
        )

    if screen_mode == ScreenMode.UNKNOWN.value:
        inferred_mode = infer_screen_mode_from_text(" ".join([activity, short_caption, " ".join(map(str, visible_text)), json.dumps(raw, ensure_ascii=False)]))
        if inferred_mode != ScreenMode.UNKNOWN.value:
            screen_mode = inferred_mode
            warnings.append("screen_mode_inferred_from_text")

    if notable_event == UniversalGameEvent.NONE.value:
        inferred_event = infer_event_from_text(" ".join([activity, short_caption, " ".join(map(str, visible_text)), json.dumps(raw, ensure_ascii=False)]))
        if inferred_event != UniversalGameEvent.NONE.value:
            notable_event = inferred_event
            warnings.append("notable_event_inferred_from_text")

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

    # Preserve requested profile fields plus any additional useful VLM keys.
    for key, value in raw.items():
        key_str = str(key)
        if key_str in universal_keys:
            continue
        if key_str in {"raw_text"}:
            continue
        profile_fields[key_str] = value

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
        raw=dict(raw),
        parse_warnings=list(warnings),
    )


def fallback_visual_result(text: str, warnings: Optional[List[str]] = None) -> VisualStateResult:
    """Return the best possible visual result when structured parsing fails.

    Even fallback tries to infer broad state from visible words instead of
    poisoning the whole pipeline with only unknown fields.
    """

    warnings = warnings or []
    raw_text = str(text or "").strip()
    compact = re.sub(r"\s+", " ", raw_text)

    salvaged = salvage_visual_fields(raw_text)
    if salvaged:
        warnings.append("fallback_salvaged_fields")
        return normalize_visual_dict(salvaged, warnings=warnings)

    inferred_mode = infer_screen_mode_from_text(compact)
    inferred_event = infer_event_from_text(compact)

    short = compact
    if len(short) > 260:
        short = short[:257].rstrip() + "..."

    confidence = Confidence.LOW.value
    if inferred_mode != ScreenMode.UNKNOWN.value or inferred_event != UniversalGameEvent.NONE.value:
        confidence = Confidence.MEDIUM.value

    return VisualStateResult(
        visible_app_or_game="League of Legends" if "league of legends" in compact.lower() else "unknown",
        screen_mode=inferred_mode,
        activity="unknown",
        visible_text=[],
        player_state="unknown",
        notable_event=inferred_event,
        urgency=int(Priority.NORMAL),
        confidence=confidence,
        short_caption=short or "The screen could not be parsed reliably.",
        profile_fields={},
        raw={"raw_text": raw_text},
        parse_warnings=list(warnings),
    )


def normalize_screen_mode(value: Any, warnings: List[str]) -> str:
    normalized = _normalize_token(value)
    aliases = {
        "game": ScreenMode.ACTIVE_GAMEPLAY.value,
        "gameplay": ScreenMode.ACTIVE_GAMEPLAY.value,
        "in_game": ScreenMode.ACTIVE_GAMEPLAY.value,
        "ingame": ScreenMode.ACTIVE_GAMEPLAY.value,
        "playing": ScreenMode.ACTIVE_GAMEPLAY.value,
        "match": ScreenMode.ACTIVE_GAMEPLAY.value,
        "shop": ScreenMode.INVENTORY_OR_SHOP.value,
        "store": ScreenMode.INVENTORY_OR_SHOP.value,
        "inventory": ScreenMode.INVENTORY_OR_SHOP.value,
        "scoreboard": ScreenMode.ACTIVE_GAMEPLAY.value,
        "death_timer": ScreenMode.DEATH_OR_FAILURE.value,
        "death": ScreenMode.DEATH_OR_FAILURE.value,
        "dead": ScreenMode.DEATH_OR_FAILURE.value,
        "champ_select": ScreenMode.LOBBY.value,
        "champion_select": ScreenMode.LOBBY.value,
        "client": ScreenMode.LAUNCHER.value,
    }
    normalized = aliases.get(normalized, normalized)
    valid = {mode.value for mode in ScreenMode}
    if normalized in valid:
        return normalized
    warnings.append(f"invalid_screen_mode:{value}")
    return infer_screen_mode_from_text(str(value or ""))


def normalize_event(value: Any, warnings: List[str]) -> str:
    normalized = _normalize_token(value)
    aliases = {
        "kill": UniversalGameEvent.PLAYER_SUCCESS.value,
        "kills": UniversalGameEvent.PLAYER_SUCCESS.value,
        "enemy_slain": UniversalGameEvent.PLAYER_SUCCESS.value,
        "double_kill": UniversalGameEvent.PLAYER_SUCCESS.value,
        "triple_kill": UniversalGameEvent.PLAYER_SUCCESS.value,
        "quadra_kill": UniversalGameEvent.PLAYER_SUCCESS.value,
        "penta_kill": UniversalGameEvent.PLAYER_SUCCESS.value,
        "death": UniversalGameEvent.PLAYER_DEATH.value,
        "dead": UniversalGameEvent.PLAYER_DEATH.value,
        "death_timer": UniversalGameEvent.PLAYER_DEATH.value,
        "low_health": UniversalGameEvent.LOW_RESOURCE.value,
        "shop": UniversalGameEvent.MENU_OR_INVENTORY_OPENED.value,
        "scoreboard": UniversalGameEvent.MENU_OR_INVENTORY_OPENED.value,
    }
    normalized = aliases.get(normalized, normalized)
    valid = {event.value for event in UniversalGameEvent}
    if normalized in valid:
        return normalized
    inferred = infer_event_from_text(str(value or ""))
    if inferred != UniversalGameEvent.NONE.value:
        warnings.append(f"inferred_notable_event_from_invalid_value:{value}")
        return inferred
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
