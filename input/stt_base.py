"""
AI Commentator v3.0
input/stt_base.py

Purpose:
    Define the pluggable speech-to-text interface used by the pipeline.

Why this exists:
    v3.0 should not be locked to Vosk forever. Vosk is a good first local STT
    engine, but the pipeline should eventually be able to swap in Whisper,
    faster-whisper, cloud STT, or a mock STT for tests without changing the
    decision, profile, or reply systems.

Design principle:
    STT engines produce speech events. They do not decide how the character
    should respond. Transcript correction and intent detection happen after STT,
    usually through ProfileManager and the intent layer.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from threading import Event, RLock
from typing import Any, Dict, List, Optional
import time

from core.events import (
    Confidence,
    EventType,
    PipelineEvent,
    Priority,
    speech_finalized,
    speech_started,
    wake_word_detected,
)


class STTEngineState(str, Enum):
    """Runtime state of an STT engine."""

    STOPPED = "stopped"
    STARTING = "starting"
    LISTENING = "listening"
    RECORDING = "recording"
    TRANSCRIBING = "transcribing"
    ERROR = "error"


@dataclass(frozen=True)
class STTSettings:
    """Common STT settings shared by STT implementations."""

    enabled: bool = True
    default_engine: str = "vosk"
    mic_device: Optional[int] = None
    sample_rate: int = 16000
    block_size: int = 8000
    min_speech_seconds: float = 0.5
    pause_seconds: float = 1.1
    min_words: int = 2
    energy_threshold: float = 0.01
    post_tts_mute_seconds: float = 1.0
    wake_words: List[str] = field(default_factory=list)
    allow_partial_wake_word_detection: bool = True
    correction_policy: str = "global_plus_profile"


@dataclass(frozen=True)
class TranscriptResult:
    """A normalized transcript result from an STT engine."""

    raw_text: str
    corrected_text: str = ""
    confidence: Confidence | str = Confidence.UNKNOWN
    duration_seconds: float = 0.0
    engine: str = "unknown"
    language: str = "en"
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def text_for_pipeline(self) -> str:
        return self.corrected_text or self.raw_text

    @property
    def word_count(self) -> int:
        return len([word for word in self.text_for_pipeline.split() if word.strip()])

    def is_usable(self, min_words: int = 1) -> bool:
        text = self.text_for_pipeline.strip()
        return bool(text) and self.word_count >= min_words

    def to_event(self, source: str = "stt") -> PipelineEvent:
        return speech_finalized(
            text=self.raw_text,
            corrected_text=self.corrected_text or self.raw_text,
            source=source,
            confidence=self.confidence,
            duration_seconds=self.duration_seconds,
            engine=self.engine,
            language=self.language,
            metadata=self.metadata,
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "raw_text": self.raw_text,
            "corrected_text": self.corrected_text or self.raw_text,
            "confidence": self.confidence.value if isinstance(self.confidence, Confidence) else str(self.confidence),
            "duration_seconds": self.duration_seconds,
            "engine": self.engine,
            "language": self.language,
            "metadata": self.metadata,
            "word_count": self.word_count,
        }


@dataclass(frozen=True)
class SpeechSegment:
    """Metadata about a detected speech segment before/after transcription."""

    started_at: float
    ended_at: float
    duration_seconds: float
    sample_rate: int
    sample_count: int
    rms_energy: float = 0.0
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "started_at": self.started_at,
            "ended_at": self.ended_at,
            "duration_seconds": self.duration_seconds,
            "sample_rate": self.sample_rate,
            "sample_count": self.sample_count,
            "rms_energy": self.rms_energy,
            "metadata": self.metadata,
        }


class BaseSTTEngine(ABC):
    """
    Abstract base class for all STT engines.

    Implementations should:
        - detect speech
        - publish SPEECH_STARTED when recording begins
        - publish WAKE_WORD_DETECTED when partial wake words are heard, if supported
        - publish SPEECH_FINALIZED when transcription completes
        - avoid responding to TTS playback when possible
    """

    engine_name = "base"

    def __init__(
        self,
        settings: STTSettings,
        event_bus: Optional[object] = None,
        logger: Optional[object] = None,
        profile_manager: Optional[object] = None,
        runtime_state: Optional[object] = None,
    ) -> None:
        self.settings = settings
        self.event_bus = event_bus
        self.logger = logger
        self.profile_manager = profile_manager
        self.runtime_state = runtime_state

        self._lock = RLock()
        self._stop_event = Event()
        self._state = STTEngineState.STOPPED
        self._last_error = ""
        self._last_transcript: Optional[TranscriptResult] = None
        self._last_speech_started_at = 0.0
        self._last_speech_finished_at = 0.0

    # ------------------------------------------------------------------
    # Lifecycle contract
    # ------------------------------------------------------------------

    @abstractmethod
    def start(self) -> None:
        """Start the STT engine."""

    @abstractmethod
    def stop(self, timeout: float = 3.0) -> None:
        """Stop the STT engine."""

    @abstractmethod
    def is_alive(self) -> bool:
        """Return True if the STT engine is actively running."""

    # ------------------------------------------------------------------
    # State helpers
    # ------------------------------------------------------------------

    @property
    def state(self) -> STTEngineState:
        with self._lock:
            return self._state

    @property
    def last_error(self) -> str:
        with self._lock:
            return self._last_error

    @property
    def last_transcript(self) -> Optional[TranscriptResult]:
        with self._lock:
            return self._last_transcript

    def stats(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "engine": self.engine_name,
                "state": self._state.value,
                "last_error": self._last_error,
                "last_transcript": self._last_transcript.to_dict() if self._last_transcript else None,
                "last_speech_started_at": self._last_speech_started_at,
                "last_speech_finished_at": self._last_speech_finished_at,
            }

    def _set_state(self, state: STTEngineState) -> None:
        with self._lock:
            self._state = state
        self._log_debug("STT", "STT state changed", engine=self.engine_name, state=state.value)

    def _set_error(self, error: BaseException | str) -> None:
        message = str(error)
        with self._lock:
            self._last_error = message
            self._state = STTEngineState.ERROR

    # ------------------------------------------------------------------
    # Shared event helpers
    # ------------------------------------------------------------------

    def publish_speech_started(self, **payload: Any) -> PipelineEvent:
        with self._lock:
            self._last_speech_started_at = time.time()

        event = speech_started(source=self.engine_name, **payload)
        self._publish(event)
        return event

    def publish_wake_word(self, wake_word: str, partial_text: str = "", **payload: Any) -> PipelineEvent:
        event = wake_word_detected(
            wake_word=wake_word,
            source=self.engine_name,
            partial_text=partial_text,
            **payload,
        )
        self._publish(event)
        return event

    def publish_transcript(self, result: TranscriptResult) -> Optional[PipelineEvent]:
        """
        Publish a transcript if it is usable under current STT settings.

        Returns the event if published, otherwise None.
        """

        if not result.is_usable(min_words=self.settings.min_words):
            self._log_debug(
                "STT",
                "Transcript ignored",
                reason="too_short_or_empty",
                transcript=result.to_dict(),
                min_words=self.settings.min_words,
            )
            return None

        with self._lock:
            self._last_transcript = result
            self._last_speech_finished_at = time.time()

        event = result.to_event(source=self.engine_name)
        self._publish(event)
        self._log_info(
            "STT",
            "Transcript finalized",
            engine=self.engine_name,
            text=result.text_for_pipeline,
            duration_seconds=round(result.duration_seconds, 3),
            word_count=result.word_count,
        )
        return event

    def correct_transcript(self, text: str) -> str:
        """
        Apply active profile corrections when a ProfileManager is available.

        Raw STT engines should call this before publishing final text. If profile
        correction fails, raw text is returned so the pipeline keeps running.
        """

        cleaned = clean_transcript_text(text)

        if self.profile_manager is None or not hasattr(self.profile_manager, "correct_transcript"):
            return cleaned

        try:
            corrected = self.profile_manager.correct_transcript(cleaned)
            return clean_transcript_text(corrected)
        except Exception as error:  # noqa: BLE001 - correction should never kill STT
            self._log_exception("STT", "Transcript correction failed", error, raw_text=text)
            return cleaned

    def should_ignore_audio_now(self) -> bool:
        """
        Return True when STT should ignore input, usually because TTS is speaking.
        """

        if self.runtime_state is None or not hasattr(self.runtime_state, "tts_is_busy"):
            return False

        try:
            if self.runtime_state.tts_is_busy():
                return True
        except Exception:
            return False

        return False

    def check_wake_words(self, text: str) -> Optional[str]:
        """Return the matched wake word, if any."""

        lowered = text.lower()
        for wake_word in self.settings.wake_words:
            word = str(wake_word).strip()
            if word and word.lower() in lowered:
                return word
        return None

    # ------------------------------------------------------------------
    # Logger/event compatibility helpers
    # ------------------------------------------------------------------

    def _publish(self, event: PipelineEvent) -> None:
        if self.event_bus is not None and hasattr(self.event_bus, "publish"):
            self.event_bus.publish(event)

    def _log_debug(self, component: str, message: str, **fields: Any) -> None:
        if self.logger is not None and hasattr(self.logger, "debug"):
            self.logger.debug(component, message, **fields)

    def _log_info(self, component: str, message: str, **fields: Any) -> None:
        if self.logger is not None and hasattr(self.logger, "info"):
            self.logger.info(component, message, **fields)

    def _log_warning(self, component: str, message: str, **fields: Any) -> None:
        if self.logger is not None and hasattr(self.logger, "warning"):
            self.logger.warning(component, message, **fields)

    def _log_exception(self, component: str, message: str, error: BaseException, **fields: Any) -> None:
        if self.logger is not None and hasattr(self.logger, "exception"):
            self.logger.exception(component, message, error, **fields)
        elif self.logger is not None and hasattr(self.logger, "error"):
            self.logger.error(component, f"{message}: {error}", **fields)


# ---------------------------------------------------------------------------
# Shared transcript helpers
# ---------------------------------------------------------------------------


def clean_transcript_text(text: str) -> str:
    """Normalize whitespace and common transcript punctuation spacing."""

    cleaned = str(text or "").strip()
    cleaned = " ".join(cleaned.split())
    return cleaned


def confidence_from_stt_metadata(metadata: Dict[str, Any]) -> Confidence:
    """
    Convert engine-specific confidence metadata into a common confidence band.

    Many local STT engines do not provide reliable confidence, so UNKNOWN is a
    valid and expected result.
    """

    value = metadata.get("confidence")
    if value is None:
        return Confidence.UNKNOWN

    try:
        score = float(value)
    except (TypeError, ValueError):
        return Confidence.UNKNOWN

    if score >= 0.9:
        return Confidence.CONFIRMED
    if score >= 0.7:
        return Confidence.HIGH
    if score >= 0.4:
        return Confidence.MEDIUM
    if score > 0:
        return Confidence.LOW
    return Confidence.UNKNOWN


def stt_settings_from_config(config: Any) -> STTSettings:
    """Create STTSettings from RuntimeConfig."""

    raw = getattr(config, "raw", {}) if hasattr(config, "raw") else {}
    stt = raw.get("stt", {}) if isinstance(raw, dict) else {}

    mic_device = stt.get("mic_device", None)
    if mic_device in ("", "none", "None"):
        mic_device = None

    return STTSettings(
        enabled=bool(stt.get("enabled", True)),
        default_engine=str(stt.get("default_engine", "vosk")),
        mic_device=int(mic_device) if mic_device is not None else None,
        sample_rate=int(stt.get("sample_rate", 16000)),
        block_size=int(stt.get("block_size", 8000)),
        min_speech_seconds=float(stt.get("min_speech_seconds", 0.5)),
        pause_seconds=float(stt.get("pause_seconds", 1.1)),
        min_words=int(stt.get("min_words", 2)),
        energy_threshold=float(stt.get("energy_threshold", 0.01)),
        post_tts_mute_seconds=float(stt.get("post_tts_mute_seconds", 1.0)),
        wake_words=[str(item) for item in stt.get("wake_words", [])],
        allow_partial_wake_word_detection=bool(stt.get("allow_partial_wake_word_detection", True)),
        correction_policy=str(stt.get("correction_policy", "global_plus_profile")),
    )


# ---------------------------------------------------------------------------
# Optional mock engine for tests
# ---------------------------------------------------------------------------


class MockSTTEngine(BaseSTTEngine):
    """Simple STT engine for tests and early orchestration without a microphone."""

    engine_name = "mock_stt"

    def start(self) -> None:
        self._set_state(STTEngineState.LISTENING)
        self._log_info("STT", "Mock STT started")

    def stop(self, timeout: float = 3.0) -> None:
        self._set_state(STTEngineState.STOPPED)
        self._log_info("STT", "Mock STT stopped")

    def is_alive(self) -> bool:
        return self.state != STTEngineState.STOPPED

    def inject_text(self, text: str, duration_seconds: float = 1.0) -> Optional[PipelineEvent]:
        """Manually inject a transcript into the pipeline."""

        self.publish_speech_started(mock=True)
        corrected = self.correct_transcript(text)
        result = TranscriptResult(
            raw_text=text,
            corrected_text=corrected,
            confidence=Confidence.CONFIRMED,
            duration_seconds=duration_seconds,
            engine=self.engine_name,
            metadata={"mock": True},
        )
        return self.publish_transcript(result)


# ---------------------------------------------------------------------------
# Optional smoke test
# ---------------------------------------------------------------------------


if __name__ == "__main__":
    settings = STTSettings(wake_words=["Jinx"], min_words=1)
    engine = MockSTTEngine(settings)
    engine.start()
    event = engine.inject_text("Jinx, what do you see?")
    engine.stop()
    print(event.to_dict() if event else "No event published")
