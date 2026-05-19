"""
AI Commentator v3.0
character/card_loader.py

Purpose:
    Load character cards and build character/personality prompts.

Why this exists:
    v3.0 separates profile intelligence from character personality.

    Profile = domain/game/app awareness.
    Character = voice, attitude, style, relationship tone, speaking rules.

    This loader is based on the useful parts of the v2.x card_reader.py design,
    but cleaned up so the character system is reusable across any game profile.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional
import base64
import json
import struct
import zlib


class CharacterCardError(Exception):
    """Raised when a character card cannot be found, loaded, or parsed."""


@dataclass(frozen=True)
class CharacterCard:
    """Normalized character card data used by the LLM layer."""

    name: str
    description: str = ""
    personality: str = ""
    scenario: str = ""
    first_message: str = ""
    message_examples: str = ""
    creator_notes: str = ""
    system_prompt: str = ""
    post_history_instructions: str = ""
    tags: List[str] = field(default_factory=list)
    source_path: Optional[Path] = None
    raw: Dict[str, Any] = field(default_factory=dict)

    def short_identity(self) -> str:
        if self.personality:
            return f"{self.name}: {self.personality[:180]}"
        if self.description:
            return f"{self.name}: {self.description[:180]}"
        return self.name


@dataclass(frozen=True)
class CharacterPromptOptions:
    """Controls how character prompts are built for live commentary."""

    max_reply_sentences_active_gameplay: int = 1
    max_reply_sentences_normal: int = 2
    max_reply_sentences_downtime: int = 3
    first_person_only: bool = True
    no_stage_directions: bool = True
    no_asterisk_actions: bool = True
    no_third_person_narration: bool = True
    answer_player_first: bool = True
    avoid_uncertain_visual_claims: bool = True
    allow_character_flavor: bool = True


class CharacterCardLoader:
    """Find and load character cards from a SillyTavern-style character folder."""

    def __init__(self, characters_dir: str | Path) -> None:
        self.characters_dir = Path(characters_dir).expanduser()

    def list_cards(self) -> List[Path]:
        """Return available PNG/JSON character cards sorted by name."""

        if not self.characters_dir.exists():
            return []

        cards = list(self.characters_dir.glob("*.png")) + list(self.characters_dir.glob("*.json"))
        return sorted(cards, key=lambda path: path.stem.lower())

    def find_card(self, name_or_path: str | Path) -> Path:
        """
        Resolve a character name or direct path to a card file.

        Matching is intentionally forgiving: exact stem first, then substring.
        """

        candidate = Path(str(name_or_path)).expanduser()
        if candidate.exists():
            return candidate.resolve()

        if not self.characters_dir.exists():
            raise CharacterCardError(f"Characters folder not found: {self.characters_dir}")

        query = str(name_or_path).lower().strip()
        cards = self.list_cards()

        for path in cards:
            if path.stem.lower() == query:
                return path.resolve()

        for path in cards:
            if query in path.stem.lower():
                return path.resolve()

        available = ", ".join(path.stem for path in cards[:40])
        if len(cards) > 40:
            available += ", ..."

        raise CharacterCardError(
            f"No character card found matching '{name_or_path}'. "
            f"Available cards: {available or 'none'}"
        )

    def load(self, name_or_path: str | Path) -> CharacterCard:
        """Find and load a normalized CharacterCard."""

        path = self.find_card(name_or_path)
        suffix = path.suffix.lower()

        if suffix == ".png":
            raw = load_png_card(path)
        elif suffix == ".json":
            raw = load_json_card(path)
        else:
            raise CharacterCardError(f"Unsupported character card type: {path.suffix}")

        return normalize_character_card(raw, source_path=path)


# ---------------------------------------------------------------------------
# Card parsing
# ---------------------------------------------------------------------------


def load_json_card(path: str | Path) -> Dict[str, Any]:
    card_path = Path(path)
    with card_path.open("r", encoding="utf-8") as file:
        data = json.load(file)
    if not isinstance(data, dict):
        raise CharacterCardError(f"JSON character card must be an object: {card_path}")
    return data


def load_png_card(path: str | Path) -> Dict[str, Any]:
    """
    Load a SillyTavern PNG card.

    Supports several common storage methods:
        1. Pillow image metadata key: chara
        2. PNG tEXt/iTXt chunks
        3. Raw byte fallback scan for embedded JSON
    """

    card_path = Path(path)

    # Method 1: Pillow metadata.
    try:
        from PIL import Image

        image = Image.open(card_path)
        chara_data = image.info.get("chara")
        if chara_data:
            return _decode_card_payload(chara_data)
    except Exception:
        pass

    # Method 2: raw PNG chunks.
    try:
        chunks = read_png_text_chunks(card_path)
        for key in ("chara", "Character", "character"):
            value = chunks.get(key)
            if value:
                try:
                    return _decode_card_payload(value)
                except Exception:
                    continue
    except Exception:
        pass

    # Method 3: raw JSON scan fallback.
    try:
        scanned = scan_raw_card_json(card_path)
        if scanned:
            return scanned
    except Exception:
        pass

    raise CharacterCardError(
        f"Could not extract character data from PNG card: {card_path.name}. "
        "The file may be corrupted or may not be a supported SillyTavern card."
    )


def read_png_text_chunks(path: str | Path) -> Dict[str, str]:
    """Read tEXt and iTXt chunks from a PNG file."""

    chunks: Dict[str, str] = {}
    card_path = Path(path)

    with card_path.open("rb") as file:
        signature = file.read(8)
        if signature != b"\x89PNG\r\n\x1a\n":
            raise CharacterCardError(f"Not a valid PNG file: {card_path}")

        while True:
            header = file.read(8)
            if len(header) < 8:
                break

            length = struct.unpack(">I", header[:4])[0]
            chunk_type = header[4:8].decode("ascii", errors="ignore")
            data = file.read(length)
            file.read(4)  # CRC

            if chunk_type == "tEXt":
                parsed = _parse_text_chunk(data)
                if parsed:
                    key, value = parsed
                    chunks[key] = value

            elif chunk_type == "iTXt":
                parsed = _parse_itxt_chunk(data)
                if parsed:
                    key, value = parsed
                    chunks[key] = value

            if chunk_type == "IEND":
                break

    return chunks


def scan_raw_card_json(path: str | Path) -> Optional[Dict[str, Any]]:
    """Best-effort fallback scan for embedded JSON objects inside a card file."""

    raw = Path(path).read_bytes()

    for marker in (b'{"spec"', b'{"name"', b'{"data"'):
        start = raw.rfind(marker)
        if start == -1:
            continue

        candidate = raw[start:]
        decoder = json.JSONDecoder()
        text = candidate.decode("utf-8", errors="ignore")

        try:
            obj, _ = decoder.raw_decode(text)
        except Exception:
            continue

        if isinstance(obj, dict):
            return obj

    return None


# ---------------------------------------------------------------------------
# Normalization
# ---------------------------------------------------------------------------


def normalize_character_card(raw: Dict[str, Any], source_path: Optional[Path] = None) -> CharacterCard:
    """
    Normalize common SillyTavern V1/V2-ish card shapes into CharacterCard.

    Many cards store useful fields under raw['data']; others use top-level fields.
    """

    data = raw.get("data", raw)
    if not isinstance(data, dict):
        raise CharacterCardError("Character card 'data' field must be an object.")

    name = _first_nonempty(data, raw, keys=("name", "char_name")) or "Unknown"

    return CharacterCard(
        name=name,
        description=_first_nonempty(data, raw, keys=("description", "char_persona")),
        personality=_first_nonempty(data, raw, keys=("personality",)),
        scenario=_first_nonempty(data, raw, keys=("scenario", "world_scenario")),
        first_message=_first_nonempty(data, raw, keys=("first_mes", "first_message", "greeting")),
        message_examples=_first_nonempty(data, raw, keys=("mes_example", "example_dialogue")),
        creator_notes=_first_nonempty(data, raw, keys=("creator_notes", "creatorcomment")),
        system_prompt=_first_nonempty(data, raw, keys=("system_prompt", "system")),
        post_history_instructions=_first_nonempty(
            data,
            raw,
            keys=("post_history_instructions", "post_history_instruction"),
        ),
        tags=_normalize_tags(data.get("tags", raw.get("tags", []))),
        source_path=source_path,
        raw=raw,
    )


def build_character_system_prompt(
    card: CharacterCard,
    options: Optional[CharacterPromptOptions] = None,
) -> str:
    """
    Build the stable character/personality prompt.

    This prompt should describe the character and live-speaking rules only.
    Game/app profile context is added separately by the LLM engine.
    """

    opts = options or CharacterPromptOptions()
    parts: List[str] = []

    parts.append(f"You are {card.name}. Stay in character at all times.")

    character_blocks = []
    if card.description:
        character_blocks.append(card.description)
    if card.personality:
        character_blocks.append(f"Personality: {card.personality}")
    if card.scenario:
        character_blocks.append(f"Scenario: {card.scenario}")
    if card.creator_notes:
        character_blocks.append(f"Creator notes: {card.creator_notes}")
    if card.system_prompt:
        character_blocks.append(f"Character system prompt: {card.system_prompt}")

    if character_blocks:
        parts.append("\n".join(character_blocks))

    rules = [
        "You are watching the player's screen in real time through short visual summaries and events.",
        "Treat screen descriptions as what you can currently observe, but do not overstate uncertain details.",
        "Speak like a live companion, not like a narrator or log reader.",
        "React to the player first when they speak directly to you.",
        "Keep replies short enough for real-time gameplay.",
    ]

    if opts.first_person_only:
        rules.append("Respond in first-person speech only.")
    if opts.no_stage_directions:
        rules.append("Do not include bracketed stage directions.")
    if opts.no_asterisk_actions:
        rules.append("Do not use asterisk actions like *laughs* or *watches*.")
    if opts.no_third_person_narration:
        rules.append("Do not narrate yourself in third person.")
    if opts.answer_player_first:
        rules.append("If the player asked a question, answer the question before adding flavor.")
    if opts.avoid_uncertain_visual_claims:
        rules.append("If visual context is low-confidence or stale, speak cautiously and avoid specific claims.")

    rules.append(
        "During active gameplay, prefer one quick sentence unless the player explicitly asks for more detail."
    )
    rules.append(
        "During menus, downtime, or post-game moments, you may use slightly more personality, but still stay concise."
    )

    parts.append("Live commentary rules:\n- " + "\n- ".join(rules))

    if card.message_examples:
        parts.append("Example dialogue style:\n" + card.message_examples)

    if card.post_history_instructions:
        parts.append("Post-history instructions:\n" + card.post_history_instructions)

    return "\n\n".join(part for part in parts if part.strip())


def character_loader_from_config(config: Any) -> CharacterCardLoader:
    """Create a CharacterCardLoader from RuntimeConfig."""

    characters_dir = getattr(config, "characters_dir", None)
    if characters_dir is None:
        raw = getattr(config, "raw", {}) if hasattr(config, "raw") else {}
        paths = raw.get("paths", {}) if isinstance(raw, dict) else {}
        characters_dir = paths.get("characters_dir", "characters")

    return CharacterCardLoader(characters_dir)


def prompt_options_from_config(config: Any) -> CharacterPromptOptions:
    """Create CharacterPromptOptions from RuntimeConfig raw character settings."""

    raw = getattr(config, "raw", {}) if hasattr(config, "raw") else {}
    character = raw.get("character", {}) if isinstance(raw, dict) else {}
    speech_rules = character.get("speech_rules", {}) if isinstance(character, dict) else {}
    max_sentences = character.get("max_reply_sentences", {}) if isinstance(character, dict) else {}

    if not isinstance(speech_rules, dict):
        speech_rules = {}
    if not isinstance(max_sentences, dict):
        max_sentences = {}

    return CharacterPromptOptions(
        max_reply_sentences_active_gameplay=int(max_sentences.get("active_gameplay", 1)),
        max_reply_sentences_normal=int(max_sentences.get("normal", 2)),
        max_reply_sentences_downtime=int(max_sentences.get("downtime", 3)),
        first_person_only=bool(speech_rules.get("first_person_only", True)),
        no_stage_directions=bool(speech_rules.get("no_stage_directions", True)),
        no_asterisk_actions=bool(speech_rules.get("no_asterisk_actions", True)),
        no_third_person_narration=bool(speech_rules.get("no_third_person_narration", True)),
        answer_player_first=bool(speech_rules.get("answer_player_first", True)),
        avoid_uncertain_visual_claims=bool(speech_rules.get("avoid_claiming_uncertain_visual_details", True)),
    )


# ---------------------------------------------------------------------------
# Low-level helpers
# ---------------------------------------------------------------------------


def _decode_card_payload(value: str | bytes) -> Dict[str, Any]:
    if isinstance(value, bytes):
        text = value.decode("utf-8", errors="ignore")
    else:
        text = str(value)

    # Most SillyTavern PNG cards store base64-encoded JSON in the chara field.
    try:
        decoded = base64.b64decode(text).decode("utf-8")
        obj = json.loads(decoded)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass

    # Some chunks may already contain raw JSON.
    try:
        obj = json.loads(text)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass

    raise CharacterCardError("Could not decode character payload as base64 JSON or raw JSON.")


def _parse_text_chunk(data: bytes) -> Optional[tuple[str, str]]:
    try:
        null_pos = data.index(b"\x00")
    except ValueError:
        return None

    key = data[:null_pos].decode("latin-1", errors="ignore")
    value = data[null_pos + 1 :].decode("latin-1", errors="ignore")
    return key, value


def _parse_itxt_chunk(data: bytes) -> Optional[tuple[str, str]]:
    try:
        null_pos = data.index(b"\x00")
    except ValueError:
        return None

    keyword = data[:null_pos].decode("latin-1", errors="ignore")
    rest = data[null_pos + 1 :]

    if len(rest) < 2:
        return None

    compression_flag = rest[0]
    compression_method = rest[1]
    rest = rest[2:]

    # Skip language tag and translated keyword, both null-terminated.
    for _ in range(2):
        try:
            null_pos = rest.index(b"\x00")
        except ValueError:
            return None
        rest = rest[null_pos + 1 :]

    try:
        if compression_flag == 1:
            if compression_method != 0:
                return None
            text = zlib.decompress(rest).decode("utf-8", errors="ignore")
        else:
            text = rest.decode("utf-8", errors="ignore")
    except Exception:
        return None

    return keyword, text


def _first_nonempty(primary: Dict[str, Any], fallback: Dict[str, Any], keys: Iterable[str]) -> str:
    for key in keys:
        value = primary.get(key)
        if value is not None and str(value).strip():
            return str(value).strip()

    for key in keys:
        value = fallback.get(key)
        if value is not None and str(value).strip():
            return str(value).strip()

    return ""


def _normalize_tags(value: Any) -> List[str]:
    if value is None:
        return []
    if isinstance(value, list):
        return [str(item).strip() for item in value if str(item).strip()]
    if isinstance(value, str):
        return [item.strip() for item in value.split(",") if item.strip()]
    return [str(value).strip()] if str(value).strip() else []


# ---------------------------------------------------------------------------
# Optional smoke test
# ---------------------------------------------------------------------------


if __name__ == "__main__":
    # This smoke test uses a minimal in-memory card rather than requiring a real
    # SillyTavern card file.
    raw_card = {
        "data": {
            "name": "Test Character",
            "description": "A sharp-tongued companion who watches the player's screen.",
            "personality": "Playful, reactive, concise.",
            "scenario": "Live real-time commentary.",
            "mes_example": "User: What happened?\nTest Character: Looks like the screen just threw you into trouble.",
        }
    }

    card = normalize_character_card(raw_card)
    prompt = build_character_system_prompt(card)
    print(card)
    print("\n--- PROMPT ---\n")
    print(prompt)
