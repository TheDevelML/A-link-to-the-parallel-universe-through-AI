"""
AI Commentator v3.0
profiles/league/league_profile.py

Purpose:
    Implement League of Legends-specific profile behavior.

Why this exists:
    profiles/league/profile.yaml provides League vocabulary and rules. This file
    adds smarter behavior on top of that data: League intent matching, screen mode
    inference, visual event mapping, and response guidance.

Design principle:
    The League profile can understand League details, but it must still report
    back to the universal core using universal categories like player_death,
    objective_progress, victory, defeat, and danger_or_damage.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import re

from core.events import Priority, ScreenMode, UniversalGameEvent, UserIntent
from profiles.base import (
    BaseProfile,
    IntentHint,
    ProfileConfig,
    ProfileDetectionResult,
    ResponseGuidance,
    VisualPromptSpec,
    load_profile_config,
)


class LeagueProfile(BaseProfile):
    """Specialized profile for League of Legends."""

    def __init__(self, config: ProfileConfig) -> None:
        super().__init__(config)
        self.intent_phrases = _normalize_phrase_map(config.raw.get("intent_phrases", {}))
        self.visual_prompt_raw = dict(config.raw.get("visual_prompt", {}) or {})
        self.safety = dict(config.raw.get("safety", {}) or {})

    # ------------------------------------------------------------------
    # Detection
    # ------------------------------------------------------------------

    def detect(self, context: Dict[str, Any]) -> ProfileDetectionResult:
        """
        Detect League from visible text, captions, app title, and profile fields.

        This should beat generic only when there is real League evidence.
        """

        haystack = _context_text(context)
        evidence: Dict[str, Any] = {"matched_terms": [], "strong_terms": []}

        strong_terms = [
            "league of legends",
            "summoner's rift",
            "summoners rift",
            "howling abyss",
            "champion select",
            "baron nashor",
            "rift herald",
            "elder dragon",
            "minions have spawned",
            "you have slain an enemy",
            "you have been slain",
            "double kill",
            "triple kill",
            "quadra kill",
            "penta kill",
        ]

        broad_terms = list(self.config.aliases) + list(self.config.app_hints)

        matched_strong = [term for term in strong_terms if term in haystack]
        matched_broad = [term for term in broad_terms if term.lower() in haystack]

        evidence["strong_terms"] = matched_strong
        evidence["matched_terms"] = matched_broad

        if matched_strong:
            confidence = min(0.98, 0.78 + 0.06 * len(matched_strong))
            return ProfileDetectionResult(
                profile_name=self.name,
                confidence=confidence,
                reason="strong League UI/text evidence matched",
                evidence=evidence,
            )

        if len(matched_broad) >= 2:
            confidence = min(0.82, 0.55 + 0.08 * len(matched_broad))
            return ProfileDetectionResult(
                profile_name=self.name,
                confidence=confidence,
                reason="multiple League profile terms matched",
                evidence=evidence,
            )

        if matched_broad:
            return ProfileDetectionResult(
                profile_name=self.name,
                confidence=0.45,
                reason="weak League profile term matched",
                evidence=evidence,
            )

        return ProfileDetectionResult(
            profile_name=self.name,
            confidence=0.0,
            reason="no League evidence matched",
            evidence=evidence,
        )

    # ------------------------------------------------------------------
    # Speech and intent
    # ------------------------------------------------------------------

    def classify_intent(self, text: str, context: Dict[str, Any]) -> Optional[IntentHint]:
        lowered = _normalize_text(text)
        if not lowered:
            return None

        phrase_hit = self._match_intent_phrase(lowered)
        if phrase_hit is not None:
            intent_name, phrase = phrase_hit
            return self._intent_hint_from_name(intent_name, phrase)

        # League-specific fallback wording that may not be in YAML.
        if any(word in lowered for word in ("dragon", "baron", "herald", "elder")) and "should" in lowered:
            return IntentHint(
                intent=UserIntent.GAMEPLAY_ADVICE,
                priority=Priority.USEFUL_ADVICE,
                confidence=0.72,
                reason="League objective advice request",
                needs_fresh_vision=True,
                needs_profile_knowledge=True,
            )

        if any(word in lowered for word in ("build", "item", "rune", "runes", "max")):
            return IntentHint(
                intent=UserIntent.BUILD_OR_STRATEGY_ADVICE,
                priority=Priority.USEFUL_ADVICE,
                confidence=0.7,
                reason="League build or strategy wording",
                needs_fresh_vision=True,
                needs_profile_knowledge=True,
            )

        return super().classify_intent(text, context)

    def _match_intent_phrase(self, lowered_text: str) -> Optional[Tuple[str, str]]:
        for intent_name, phrases in self.intent_phrases.items():
            for phrase in phrases:
                if phrase and phrase in lowered_text:
                    return intent_name, phrase
        return None

    def _intent_hint_from_name(self, intent_name: str, phrase: str) -> IntentHint:
        if intent_name == "screen_question":
            return IntentHint(
                intent=UserIntent.SCREEN_QUESTION,
                priority=Priority.USEFUL_ADVICE,
                confidence=0.82,
                reason=f"matched League screen question phrase: {phrase}",
                needs_fresh_vision=True,
            )

        if intent_name == "gameplay_advice":
            return IntentHint(
                intent=UserIntent.GAMEPLAY_ADVICE,
                priority=Priority.USEFUL_ADVICE,
                confidence=0.78,
                reason=f"matched League gameplay advice phrase: {phrase}",
                needs_fresh_vision=True,
                needs_profile_knowledge=True,
            )

        if intent_name == "build_or_strategy_advice":
            return IntentHint(
                intent=UserIntent.BUILD_OR_STRATEGY_ADVICE,
                priority=Priority.USEFUL_ADVICE,
                confidence=0.82,
                reason=f"matched League build/strategy phrase: {phrase}",
                needs_fresh_vision=True,
                needs_profile_knowledge=True,
            )

        if intent_name == "system_command":
            return IntentHint(
                intent=UserIntent.SYSTEM_COMMAND,
                priority=Priority.SYSTEM_COMMAND,
                confidence=0.76,
                reason=f"matched League system command phrase: {phrase}",
            )

        if intent_name == "stop_or_mute":
            return IntentHint(
                intent=UserIntent.STOP_OR_MUTE,
                priority=Priority.SYSTEM_COMMAND,
                confidence=0.95,
                reason=f"matched League stop/mute phrase: {phrase}",
            )

        return IntentHint(
            intent=UserIntent.UNKNOWN,
            priority=Priority.NORMAL,
            confidence=0.4,
            reason=f"matched unknown League intent bucket: {intent_name}",
        )

    # ------------------------------------------------------------------
    # Visual support
    # ------------------------------------------------------------------

    def visual_prompt_spec(self, context: Dict[str, Any]) -> VisualPromptSpec:
        raw = self.visual_prompt_raw
        return VisualPromptSpec(
            profile_name=self.name,
            extra_instructions=str(raw.get("extra_instructions", "")).strip(),
            extra_schema_fields=_string_dict(raw.get("extra_schema_fields", {})),
            important_regions=_string_dict(raw.get("important_regions", {})),
            event_vocabulary=_string_list(raw.get("event_vocabulary", [])),
        )

    def map_visual_event(self, visual_state: Dict[str, Any]) -> UniversalGameEvent | str:
        explicit = super().map_visual_event(visual_state)
        if explicit != UniversalGameEvent.NONE:
            return explicit

        haystack = _visual_text(visual_state)
        if not haystack:
            return UniversalGameEvent.NONE

        # Strong League event rules first.
        if any(term in haystack for term in ("you have been slain", "death recap", "respawning")):
            return UniversalGameEvent.PLAYER_DEATH

        if any(term in haystack for term in ("defeat", "surrendered")):
            return UniversalGameEvent.DEFEAT

        if any(term in haystack for term in ("victory", "nexus destroyed")):
            return UniversalGameEvent.VICTORY

        if any(term in haystack for term in ("you have slain an enemy", "enemy slain", "double kill", "triple kill", "quadra kill", "penta kill", "ace")):
            return UniversalGameEvent.PLAYER_SUCCESS

        if any(term in haystack for term in ("dragon", "baron", "rift herald", "elder dragon", "inhibitor", "turret destroyed")):
            return UniversalGameEvent.OBJECTIVE_PROGRESS

        if any(term in haystack for term in ("low health", "not enough mana", "under attack", "retreat", "danger")):
            return UniversalGameEvent.DANGER_OR_DAMAGE

        if any(term in haystack for term in ("shop", "recommended", "all items", "item sets")):
            return UniversalGameEvent.MENU_OR_INVENTORY_OPENED

        # YAML event terms as fallback.
        best_event = UniversalGameEvent.NONE
        best_score = 0
        for event_name, terms in self.config.event_terms.items():
            score = 0
            for term in terms:
                normalized = _normalize_text(term)
                if normalized and normalized in haystack:
                    score += max(1, len(normalized.split()))
            if score > best_score:
                best_score = score
                best_event = _event_from_name(event_name)

        return best_event if best_score > 0 else UniversalGameEvent.NONE

    def infer_screen_mode(self, visual_state: Dict[str, Any]) -> str:
        current = str(visual_state.get("screen_mode", "unknown") or "unknown").lower()
        if current and current != ScreenMode.UNKNOWN.value:
            return current

        text = _visual_text(visual_state)
        league_phase = str(visual_state.get("league_phase", "") or "").lower()
        profile_fields = visual_state.get("profile_fields")
        if isinstance(profile_fields, dict):
            league_phase = league_phase or str(profile_fields.get("league_phase", "") or "").lower()

        if league_phase in ("launcher",):
            return ScreenMode.LAUNCHER.value
        if league_phase in ("champion_select",):
            return ScreenMode.LOBBY.value
        if league_phase in ("loading",):
            return ScreenMode.LOADING.value
        if league_phase in ("shop",):
            return ScreenMode.INVENTORY_OR_SHOP.value
        if league_phase in ("death_timer",):
            return ScreenMode.DEATH_OR_FAILURE.value
        if league_phase in ("post_game",):
            return ScreenMode.POST_GAME.value
        if league_phase in ("laning", "roaming", "teamfight", "objective_setup"):
            return ScreenMode.ACTIVE_GAMEPLAY.value

        checks = [
            (ScreenMode.LOBBY.value, ("champion select", "ban", "pick", "runes", "summoner spells")),
            (ScreenMode.LOADING.value, ("loading", "summoner's rift", "howling abyss", "waiting for players")),
            (ScreenMode.INVENTORY_OR_SHOP.value, ("shop", "recommended", "all items", "item sets")),
            (ScreenMode.DEATH_OR_FAILURE.value, ("you have been slain", "death recap", "respawning")),
            (ScreenMode.VICTORY_OR_SUCCESS.value, ("victory",)),
            (ScreenMode.POST_GAME.value, ("honor a teammate", "damage dealt", "post-game", "continue")),
        ]

        for mode, terms in checks:
            if any(term in text for term in terms):
                return mode

        if any(term in text for term in ("league", "minions", "dragon", "baron", "turret", "inhibitor", "summoner", "health mana", "ability cooldown", "kda")):
            return ScreenMode.ACTIVE_GAMEPLAY.value

        return ScreenMode.UNKNOWN.value

    # ------------------------------------------------------------------
    # Response guidance
    # ------------------------------------------------------------------

    def response_guidance(self, context: Dict[str, Any]) -> ResponseGuidance:
        base = super().response_guidance(context)

        screen_mode = str(context.get("screen_mode", "unknown"))
        last_intent = str(context.get("last_user_intent", "unknown"))
        notable_event = str(context.get("notable_event", UniversalGameEvent.NONE.value))
        tts_is_speaking = bool(context.get("tts_is_speaking", False))

        profile_fields = context.get("profile_fields", {})
        if not isinstance(profile_fields, dict):
            profile_fields = {}

        league_phase = str(profile_fields.get("league_phase", context.get("league_phase", "unknown"))).lower()
        fight_state = str(profile_fields.get("fight_state", context.get("fight_state", "unknown"))).lower()
        shop_open = str(profile_fields.get("shop_open", context.get("shop_open", "unknown"))).lower()
        health_mana_state = str(profile_fields.get("health_mana_state", context.get("health_mana_state", "unknown"))).lower()

        if last_intent == UserIntent.STOP_OR_MUTE.value:
            return base

        if fight_state in ("teamfight", "skirmish", "chasing", "escaping") or league_phase == "teamfight":
            return ResponseGuidance(
                should_respond=not tts_is_speaking or int(base.priority) >= int(Priority.URGENT),
                priority=max_priority(base.priority, Priority.USEFUL_ADVICE),
                response_mode="active_gameplay",
                needs_fresh_vision=base.needs_fresh_vision,
                needs_profile_knowledge=True,
                allow_banter=False,
                max_sentences=2,
                reason="League combat/teamfight should stay short",
            )

        if notable_event in (UniversalGameEvent.PLAYER_DEATH.value, UniversalGameEvent.DEFEAT.value):
            return ResponseGuidance(
                should_respond=True,
                priority=Priority.URGENT,
                response_mode="reaction",
                needs_fresh_vision=False,
                needs_profile_knowledge=True,
                allow_banter=True,
                max_sentences=2,
                reason="League major negative event",
            )

        if notable_event in (UniversalGameEvent.PLAYER_SUCCESS.value, UniversalGameEvent.VICTORY.value):
            return ResponseGuidance(
                should_respond=True,
                priority=Priority.URGENT,
                response_mode="reaction",
                needs_fresh_vision=False,
                needs_profile_knowledge=True,
                allow_banter=True,
                max_sentences=2,
                reason="League major positive event",
            )

        if shop_open == "true" or league_phase == "shop" or screen_mode == ScreenMode.INVENTORY_OR_SHOP.value:
            return ResponseGuidance(
                should_respond=True,
                priority=max_priority(base.priority, Priority.NORMAL),
                response_mode="advice" if last_intent in (UserIntent.GAMEPLAY_ADVICE.value, UserIntent.BUILD_OR_STRATEGY_ADVICE.value) else "downtime",
                needs_fresh_vision=base.needs_fresh_vision,
                needs_profile_knowledge=True,
                allow_banter=True,
                max_sentences=2,
                reason="League shop/death timer allows short advice",
            )

        if league_phase in ("champion_select", "post_game") or screen_mode in (ScreenMode.LOBBY.value, ScreenMode.POST_GAME.value):
            return ResponseGuidance(
                should_respond=True,
                priority=base.priority,
                response_mode="downtime",
                needs_fresh_vision=base.needs_fresh_vision,
                needs_profile_knowledge=True,
                allow_banter=True,
                max_sentences=2 if league_phase == "champion_select" else 3,
                reason="League lobby/post-game downtime",
            )

        if health_mana_state in ("low_health", "low_health_and_mana", "dead"):
            return ResponseGuidance(
                should_respond=True,
                priority=max_priority(base.priority, Priority.USEFUL_ADVICE),
                response_mode="active_gameplay",
                needs_fresh_vision=False,
                needs_profile_knowledge=True,
                allow_banter=False,
                max_sentences=2,
                reason="League low health/death state",
            )

        if last_intent in (UserIntent.GAMEPLAY_ADVICE.value, UserIntent.BUILD_OR_STRATEGY_ADVICE.value, UserIntent.SCREEN_QUESTION.value):
            return ResponseGuidance(
                should_respond=True,
                priority=Priority.USEFUL_ADVICE,
                response_mode="advice",
                needs_fresh_vision=base.needs_fresh_vision,
                needs_profile_knowledge=True,
                allow_banter=False,
                max_sentences=2,
                reason="League user requested help",
            )

        if screen_mode == ScreenMode.ACTIVE_GAMEPLAY.value:
            return ResponseGuidance(
                should_respond=not tts_is_speaking,
                priority=base.priority,
                response_mode="active_gameplay",
                needs_fresh_vision=False,
                needs_profile_knowledge=True,
                allow_banter=False,
                max_sentences=2,
                reason="League active gameplay concise default",
            )

        return base

    def domain_context_block(self, context: Dict[str, Any]) -> str:
        return (
            "Active profile: League of Legends. Use League-aware terminology only when supported by visible context or the player's words. "
            "During active gameplay, keep callouts short and practical. During champion select, shop, death timer, or post-game, brief advice or banter is allowed. "
            "Map observations to broad League ideas like lane pressure, objectives, recall timing, health/mana state, shop decisions, and teamfight danger. "
            "Do not give confident build advice without champion, role, matchup, or visible shop context."
        )


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------


def load_league_profile(path: str | Path) -> LeagueProfile:
    config = load_profile_config(path)
    return LeagueProfile(config)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def max_priority(a: Priority, b: Priority) -> Priority:
    return a if int(a) >= int(b) else b


def _normalize_text(text: Any) -> str:
    text = str(text or "").lower()
    text = re.sub(r"[^a-z0-9'\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _normalize_phrase_map(value: Any) -> Dict[str, List[str]]:
    if not isinstance(value, dict):
        return {}
    normalized: Dict[str, List[str]] = {}
    for key, phrases in value.items():
        if isinstance(phrases, list):
            normalized[str(key)] = [_normalize_text(phrase) for phrase in phrases if _normalize_text(phrase)]
        elif phrases:
            normalized[str(key)] = [_normalize_text(phrases)]
    return normalized


def _string_list(value: Any) -> List[str]:
    if value is None:
        return []
    if isinstance(value, list):
        return [str(item) for item in value if str(item).strip()]
    text = str(value).strip()
    return [text] if text else []


def _string_dict(value: Any) -> Dict[str, str]:
    if not isinstance(value, dict):
        return {}
    return {str(key): str(item) for key, item in value.items()}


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

    for nested_key in ("profile_fields", "visual_context", "latest_visual_state", "raw", "raw_visual"):
        nested = context.get(nested_key)
        if isinstance(nested, dict):
            parts.extend(_flatten_text_values(nested, limit=120))
        elif nested:
            parts.append(str(nested))

    recent_game_events = context.get("recent_game_events")
    if isinstance(recent_game_events, list):
        for event in recent_game_events[-5:]:
            parts.append(str(event))

    return _normalize_text("\n".join(parts))


def _flatten_text_values(value: Any, limit: int = 120) -> List[str]:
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


def _visual_text(visual_state: Dict[str, Any]) -> str:
    return _context_text(visual_state)


def _event_from_name(name: str) -> UniversalGameEvent:
    normalized = str(name or "").strip().lower()
    for event in UniversalGameEvent:
        if normalized == event.value:
            return event
    try:
        return UniversalGameEvent[normalized.upper()]
    except KeyError:
        return UniversalGameEvent.UNKNOWN_NOTABLE_CHANGE


# ---------------------------------------------------------------------------
# Optional smoke test
# ---------------------------------------------------------------------------


if __name__ == "__main__":
    profile_path = Path(__file__).with_name("profile.yaml")
    profile = load_league_profile(profile_path)

    context = {
        "visible_app_or_game": "League of Legends",
        "visual_caption": "The screen shows You have been slain and a death recap.",
        "screen_mode": "unknown",
        "last_user_text": "Jinx, should I recall?",
    }

    print(profile.detect(context))
    print(profile.correct_transcript("should i play buy or jinks"))
    print(profile.classify_intent("should I take dragon", context))
    print(profile.map_visual_event({"short_caption": "You have been slain. Death recap is visible."}))
    print(profile.infer_screen_mode({"short_caption": "You have been slain. Death recap is visible."}))
    print(profile.response_guidance(context))
