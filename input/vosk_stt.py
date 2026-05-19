"""
AI Commentator v3.0
input/vosk_stt.py

Purpose:
    Implement the first real microphone/STT engine using Vosk.

Why this exists:
    Vosk was already proven usable in the v2.x prototype. In v3.0 it becomes a
    pluggable STT engine instead of being tangled directly into the main script.

Responsibilities:
    - Listen to the configured microphone
    - Detect speech using RMS energy
    - Record an utterance until silence/pause threshold
    - Transcribe with Vosk
    - Apply active profile transcript corrections
    - Publish SPEECH_STARTED, WAKE_WORD_DETECTED, and SPEECH_FINALIZED events
    - Avoid listening to the assistant's own TTS when runtime state says TTS is busy
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from threading import Thread
from typing import Any, List, Optional
import json
import time

import numpy as np
import sounddevice as sd
from scipy.signal import resample_poly
from vosk import KaldiRecognizer, Model

from core.events import Confidence
from input.stt_base import (
    BaseSTTEngine,
    SpeechSegment,
    STTEngineState,
    STTSettings,
    TranscriptResult,
    stt_settings_from_config,
)


@dataclass(frozen=True)
class VoskSettings:
    """Vosk-specific settings."""

    model_path: Path
    sample_rate: int = 16000
    block_size: int = 8000
    mic_device: Optional[int] = None
    min_speech_seconds: float = 0.5
    pause_seconds: float = 1.1
    min_words: int = 2
    energy_threshold: float = 0.01
    post_tts_mute_seconds: float = 1.0
    wake_words: tuple[str, ...] = ()
    allow_partial_wake_word_detection: bool = True


class VoskSTTEngine(BaseSTTEngine):
    """Microphone STT engine powered by Vosk."""

    engine_name = "vosk"

    def __init__(
        self,
        settings: STTSettings,
        vosk_settings: VoskSettings,
        event_bus: Optional[object] = None,
        logger: Optional[object] = None,
        profile_manager: Optional[object] = None,
        runtime_state: Optional[object] = None,
    ) -> None:
        super().__init__(
            settings=settings,
            event_bus=event_bus,
            logger=logger,
            profile_manager=profile_manager,
            runtime_state=runtime_state,
        )
        self.vosk_settings = vosk_settings
        self._worker: Optional[Thread] = None
        self._model: Optional[Model] = None
        self._last_tts_busy_until = 0.0
        self._last_partial_wake_word = ""
        self._last_partial_wake_at = 0.0

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def start(self) -> None:
        if not self.settings.enabled:
            self._log_info("STT", "Vosk STT disabled by config")
            return

        with self._lock:
            if self._worker is not None and self._worker.is_alive():
                return
            self._stop_event.clear()
            self._set_state(STTEngineState.STARTING)

        self._load_model()

        self._worker = Thread(target=self._listen_loop, name="VoskSTT", daemon=True)
        self._worker.start()

        self._log_info(
            "STT",
            "Vosk STT started",
            model_path=str(self.vosk_settings.model_path),
            sample_rate=self.settings.sample_rate,
            block_size=self.settings.block_size,
            mic_device=self.settings.mic_device,
            wake_words=list(self.settings.wake_words),
        )

    def stop(self, timeout: float = 3.0) -> None:
        self._stop_event.set()
        worker = self._worker
        if worker is not None and worker.is_alive():
            worker.join(timeout=timeout)
        self._set_state(STTEngineState.STOPPED)
        self._log_info("STT", "Vosk STT stopped", stats=self.stats())

    def is_alive(self) -> bool:
        worker = self._worker
        return worker is not None and worker.is_alive()

    # ------------------------------------------------------------------
    # Model and device setup
    # ------------------------------------------------------------------

    def _load_model(self) -> None:
        model_path = self.vosk_settings.model_path
        if not model_path.exists():
            raise FileNotFoundError(f"Vosk model path not found: {model_path}")

        try:
            self._model = Model(str(model_path))
        except Exception as error:  # noqa: BLE001
            self._set_error(error)
            self._log_exception("STT", "Failed to load Vosk model", error, model_path=str(model_path))
            raise

    def _input_device(self) -> Optional[int]:
        return self.settings.mic_device

    # ------------------------------------------------------------------
    # Listening loop
    # ------------------------------------------------------------------

    def _listen_loop(self) -> None:
        if self._model is None:
            self._set_error("Vosk model is not loaded.")
            return

        self._set_state(STTEngineState.LISTENING)

        try:
            with sd.InputStream(
                samplerate=self.settings.sample_rate,
                channels=1,
                dtype="float32",
                blocksize=self.settings.block_size,
                device=self._input_device(),
            ) as stream:
                self._log_info("STT", "Microphone stream opened", device=self._input_device())

                while not self._stop_event.is_set():
                    if self._should_mute_for_tts():
                        time.sleep(0.05)
                        continue

                    block, _overflowed = stream.read(self.settings.block_size)
                    audio = np.asarray(block, dtype=np.float32).reshape(-1)
                    energy = rms_energy(audio)

                    if energy >= self.settings.energy_threshold:
                        self._handle_speech_onset(stream, first_block=audio, first_energy=energy)

        except Exception as error:  # noqa: BLE001
            self._set_error(error)
            self._log_exception("STT", "Vosk listening loop failed", error)

    def _handle_speech_onset(self, stream: sd.InputStream, first_block: np.ndarray, first_energy: float) -> None:
        if self._model is None:
            return

        self._set_state(STTEngineState.RECORDING)
        speech_start = time.time()
        self.publish_speech_started(rms_energy=round(first_energy, 6))

        blocks: List[np.ndarray] = [first_block]
        energies: List[float] = [first_energy]
        last_voice_time = speech_start

        while not self._stop_event.is_set():
            if self._should_mute_for_tts():
                self._log_debug("STT", "Speech capture cancelled because TTS became active")
                self._set_state(STTEngineState.LISTENING)
                return

            block, _overflowed = stream.read(self.settings.block_size)
            audio = np.asarray(block, dtype=np.float32).reshape(-1)
            energy = rms_energy(audio)
            now = time.time()

            blocks.append(audio)
            energies.append(energy)

            if energy >= self.settings.energy_threshold:
                last_voice_time = now

                if self.settings.allow_partial_wake_word_detection:
                    self._try_partial_wake_word(blocks)

            if now - last_voice_time >= self.settings.pause_seconds:
                break

        speech_end = time.time()
        duration = speech_end - speech_start

        if duration < self.settings.min_speech_seconds:
            self._log_debug(
                "STT",
                "Speech segment ignored",
                reason="too_short",
                duration_seconds=round(duration, 3),
                min_speech_seconds=self.settings.min_speech_seconds,
            )
            self._set_state(STTEngineState.LISTENING)
            return

        audio_full = np.concatenate(blocks) if blocks else np.array([], dtype=np.float32)
        segment = SpeechSegment(
            started_at=speech_start,
            ended_at=speech_end,
            duration_seconds=duration,
            sample_rate=self.settings.sample_rate,
            sample_count=int(audio_full.shape[0]),
            rms_energy=float(np.mean(energies)) if energies else 0.0,
        )

        self._set_state(STTEngineState.TRANSCRIBING)
        self._transcribe_and_publish(audio_full, segment)
        self._set_state(STTEngineState.LISTENING)

    # ------------------------------------------------------------------
    # Transcription
    # ------------------------------------------------------------------

    def _transcribe_and_publish(self, audio_float32: np.ndarray, segment: SpeechSegment) -> None:
        if self._model is None:
            return

        try:
            pcm16 = float32_to_pcm16(audio_float32)
            recognizer = KaldiRecognizer(self._model, self.settings.sample_rate)
            recognizer.SetWords(True)

            recognizer.AcceptWaveform(pcm16.tobytes())
            result_json = recognizer.FinalResult()
            result = json.loads(result_json)

            raw_text = str(result.get("text", "")).strip()
            if not raw_text:
                self._log_debug("STT", "No transcript recognized", segment=segment.to_dict())
                return

            wake_word = self.check_wake_words(raw_text)
            if wake_word:
                self.publish_wake_word(wake_word=wake_word, partial_text=raw_text, final=True)

            corrected = self.correct_transcript(raw_text)
            transcript = TranscriptResult(
                raw_text=raw_text,
                corrected_text=corrected,
                confidence=Confidence.UNKNOWN,
                duration_seconds=segment.duration_seconds,
                engine=self.engine_name,
                language="en",
                metadata={
                    "segment": segment.to_dict(),
                    "vosk_raw": result,
                },
            )
            self.publish_transcript(transcript)

        except Exception as error:  # noqa: BLE001
            self._set_error(error)
            self._log_exception("STT", "Vosk transcription failed", error, segment=segment.to_dict())

    def _try_partial_wake_word(self, blocks: List[np.ndarray]) -> None:
        """
        Best-effort partial wake-word detection.

        Vosk partial recognition is not free. To avoid heavy repeated decoding,
        this checks at most about once per second and only for wake words.
        """

        now = time.time()
        if now - self._last_partial_wake_at < 1.0:
            return
        self._last_partial_wake_at = now

        if self._model is None or not self.settings.wake_words:
            return

        # Keep partial decode bounded so it does not grow forever during long speech.
        recent_blocks = blocks[-4:]
        if not recent_blocks:
            return

        try:
            audio = np.concatenate(recent_blocks)
            pcm16 = float32_to_pcm16(audio)
            recognizer = KaldiRecognizer(self._model, self.settings.sample_rate)
            recognizer.AcceptWaveform(pcm16.tobytes())
            partial = json.loads(recognizer.FinalResult()).get("text", "")
            wake_word = self.check_wake_words(str(partial))

            if wake_word and wake_word != self._last_partial_wake_word:
                self._last_partial_wake_word = wake_word
                self.publish_wake_word(wake_word=wake_word, partial_text=str(partial), final=False)

        except Exception as error:  # noqa: BLE001
            self._log_debug("STT", "Partial wake-word check failed", error=str(error))

    # ------------------------------------------------------------------
    # TTS mute handling
    # ------------------------------------------------------------------

    def _should_mute_for_tts(self) -> bool:
        if self.should_ignore_audio_now():
            self._last_tts_busy_until = time.time() + self.settings.post_tts_mute_seconds
            return True

        if time.time() < self._last_tts_busy_until:
            return True

        return False


# ---------------------------------------------------------------------------
# Audio helpers
# ---------------------------------------------------------------------------


def rms_energy(audio_float32: np.ndarray) -> float:
    if audio_float32.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(np.square(audio_float32.astype(np.float32)))))


def float32_to_pcm16(audio_float32: np.ndarray) -> np.ndarray:
    clipped = np.clip(audio_float32, -1.0, 1.0)
    return (clipped * 32767.0).astype(np.int16)


def resample_audio(audio_float32: np.ndarray, source_rate: int, target_rate: int) -> np.ndarray:
    """Resample float32 mono audio if needed."""

    if source_rate == target_rate:
        return audio_float32.astype(np.float32)

    # Use rational approximation through gcd for stable polyphase resampling.
    import math

    gcd = math.gcd(source_rate, target_rate)
    up = target_rate // gcd
    down = source_rate // gcd
    return resample_poly(audio_float32, up, down).astype(np.float32)


# ---------------------------------------------------------------------------
# Construction from config
# ---------------------------------------------------------------------------


def vosk_settings_from_config(config: Any, stt_settings: STTSettings) -> VoskSettings:
    model_path = Path(getattr(config, "vosk_model_path", "models/vosk")).expanduser()

    return VoskSettings(
        model_path=model_path,
        sample_rate=stt_settings.sample_rate,
        block_size=stt_settings.block_size,
        mic_device=stt_settings.mic_device,
        min_speech_seconds=stt_settings.min_speech_seconds,
        pause_seconds=stt_settings.pause_seconds,
        min_words=stt_settings.min_words,
        energy_threshold=stt_settings.energy_threshold,
        post_tts_mute_seconds=stt_settings.post_tts_mute_seconds,
        wake_words=tuple(stt_settings.wake_words),
        allow_partial_wake_word_detection=stt_settings.allow_partial_wake_word_detection,
    )


def vosk_stt_from_config(
    config: Any,
    event_bus: Optional[object] = None,
    logger: Optional[object] = None,
    profile_manager: Optional[object] = None,
    runtime_state: Optional[object] = None,
) -> VoskSTTEngine:
    stt_settings = stt_settings_from_config(config)
    vosk_settings = vosk_settings_from_config(config, stt_settings)

    return VoskSTTEngine(
        settings=stt_settings,
        vosk_settings=vosk_settings,
        event_bus=event_bus,
        logger=logger,
        profile_manager=profile_manager,
        runtime_state=runtime_state,
    )


# ---------------------------------------------------------------------------
# Audio device helper
# ---------------------------------------------------------------------------


def list_input_devices() -> List[dict[str, Any]]:
    """Return available sounddevice input devices."""

    devices = sd.query_devices()
    results: List[dict[str, Any]] = []

    for index, device in enumerate(devices):
        if int(device.get("max_input_channels", 0)) > 0:
            results.append(
                {
                    "index": index,
                    "name": device.get("name"),
                    "max_input_channels": device.get("max_input_channels"),
                    "default_samplerate": device.get("default_samplerate"),
                }
            )

    return results


# ---------------------------------------------------------------------------
# Optional smoke test
# ---------------------------------------------------------------------------


if __name__ == "__main__":
    print("Available audio input devices:")
    for item in list_input_devices():
        print(f"  [{item['index']}] {item['name']} | channels={item['max_input_channels']} | rate={int(item['default_samplerate'])}Hz")
    print("\nVoskSTTEngine is usually started from main.py with config and event bus.")
