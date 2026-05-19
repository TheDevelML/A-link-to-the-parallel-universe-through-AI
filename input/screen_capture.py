"""
AI Commentator v3.0
input/screen_capture.py

Purpose:
    Capture the user's screen in a universal, game-agnostic way.

Why this exists:
    Screen capture is the first visual input layer. It should not know about any
    specific game. It only captures frames, stores the latest frame safely, emits
    lightweight frame events, and exposes resized/encoded frames for perception.

Design notes:
    - Actual image bytes are kept inside this module, not RuntimeState.
    - RuntimeState only receives frame metadata through FRAME_CAPTURED events.
    - Perception modules can request the latest frame when they need VLM input.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from threading import Event, RLock, Thread
from typing import Any, Optional, Tuple
from uuid import uuid4
import base64
import time

import cv2
import numpy as np
from mss import mss

from core.events import frame_captured, PipelineEvent


@dataclass(frozen=True)
class CaptureSettings:
    """Screen capture settings from config/default.yaml."""

    enabled: bool = True
    monitor_index: int = 1
    capture_fps: float = 6.0
    stored_frame_width: int = 1280
    stored_frame_height: int = 720
    vlm_frame_width: int = 960
    vlm_frame_height: int = 540
    jpeg_quality: int = 85
    keep_latest_frame: bool = True
    save_debug_frames: bool = False
    screenshots_dir: Optional[Path] = None


@dataclass(frozen=True)
class CapturedFrame:
    """A captured frame and lightweight metadata."""

    frame_id: str
    frame_bgr: np.ndarray
    width: int
    height: int
    monitor_index: int
    captured_at: float

    def age_seconds(self) -> float:
        return time.time() - self.captured_at


class ScreenCapture:
    """
    Threaded screen capture service.

    It continuously captures the selected monitor, stores the latest frame, and
    publishes FRAME_CAPTURED metadata events. It does not call the VLM directly.
    """

    def __init__(
        self,
        settings: CaptureSettings,
        event_bus: Optional[object] = None,
        logger: Optional[object] = None,
    ) -> None:
        self.settings = settings
        self.event_bus = event_bus
        self.logger = logger

        self._lock = RLock()
        self._stop_event = Event()
        self._worker: Optional[Thread] = None
        self._latest_frame: Optional[CapturedFrame] = None
        self._last_gray_small: Optional[np.ndarray] = None

        self.frames_captured = 0
        self.capture_errors = 0
        self.last_error: str = ""

        if self.settings.save_debug_frames and self.settings.screenshots_dir is not None:
            self.settings.screenshots_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def start(self) -> None:
        """Start the capture worker thread."""

        if not self.settings.enabled:
            self._log_info("CAPTURE", "Screen capture disabled by config")
            return

        with self._lock:
            if self._worker is not None and self._worker.is_alive():
                return

            self._stop_event.clear()
            self._worker = Thread(target=self._capture_loop, name="ScreenCapture", daemon=True)
            self._worker.start()

        self._log_info(
            "CAPTURE",
            "Screen capture started",
            monitor_index=self.settings.monitor_index,
            capture_fps=self.settings.capture_fps,
            stored_size=f"{self.settings.stored_frame_width}x{self.settings.stored_frame_height}",
            vlm_size=f"{self.settings.vlm_frame_width}x{self.settings.vlm_frame_height}",
        )

    def stop(self, timeout: float = 3.0) -> None:
        """Stop the capture worker thread."""

        self._stop_event.set()
        worker = self._worker
        if worker is not None and worker.is_alive():
            worker.join(timeout=timeout)

        self._log_info("CAPTURE", "Screen capture stopped", stats=self.stats())

    # ------------------------------------------------------------------
    # Frame access
    # ------------------------------------------------------------------

    def latest_frame(self, max_age_seconds: Optional[float] = None) -> Optional[CapturedFrame]:
        """
        Return a copy of the latest captured frame.

        A copy is returned so perception code can resize/encode safely without
        racing the capture thread.
        """

        with self._lock:
            frame = self._latest_frame
            if frame is None:
                return None

            if max_age_seconds is not None and frame.age_seconds() > max_age_seconds:
                return None

            return CapturedFrame(
                frame_id=frame.frame_id,
                frame_bgr=frame.frame_bgr.copy(),
                width=frame.width,
                height=frame.height,
                monitor_index=frame.monitor_index,
                captured_at=frame.captured_at,
            )

    def latest_frame_b64_for_vlm(self, max_age_seconds: Optional[float] = None) -> Optional[str]:
        """Return the latest frame resized and JPEG/base64 encoded for VLM input."""

        frame = self.latest_frame(max_age_seconds=max_age_seconds)
        if frame is None:
            return None
        return encode_frame_b64(
            frame.frame_bgr,
            width=self.settings.vlm_frame_width,
            height=self.settings.vlm_frame_height,
            jpeg_quality=self.settings.jpeg_quality,
        )

    def latest_frame_metadata(self) -> dict[str, Any]:
        with self._lock:
            frame = self._latest_frame
            if frame is None:
                return {
                    "has_frame": False,
                    "frames_captured": self.frames_captured,
                    "capture_errors": self.capture_errors,
                    "last_error": self.last_error,
                }

            return {
                "has_frame": True,
                "frame_id": frame.frame_id,
                "width": frame.width,
                "height": frame.height,
                "monitor_index": frame.monitor_index,
                "captured_at": frame.captured_at,
                "age_seconds": round(frame.age_seconds(), 3),
                "frames_captured": self.frames_captured,
                "capture_errors": self.capture_errors,
                "last_error": self.last_error,
            }

    # ------------------------------------------------------------------
    # Capture internals
    # ------------------------------------------------------------------

    def _capture_loop(self) -> None:
        interval = 1.0 / max(0.1, float(self.settings.capture_fps))
        next_capture_time = 0.0

        try:
            with mss() as screen_capture:
                monitor = self._select_monitor(screen_capture)

                while not self._stop_event.is_set():
                    now = time.perf_counter()
                    if now < next_capture_time:
                        time.sleep(min(0.02, next_capture_time - now))
                        continue

                    next_capture_time = now + interval
                    self._capture_once(screen_capture, monitor)

        except Exception as error:  # noqa: BLE001 - capture should report failure clearly
            self.capture_errors += 1
            self.last_error = str(error)
            self._log_exception("CAPTURE", "Capture loop failed", error)

    def _select_monitor(self, screen_capture: mss) -> dict[str, int]:
        monitors = screen_capture.monitors
        index = int(self.settings.monitor_index)

        if index < 0 or index >= len(monitors):
            self._log_warning(
                "CAPTURE",
                "Requested monitor index out of range; using primary monitor index 1",
                requested=index,
                available=len(monitors) - 1,
            )
            index = 1 if len(monitors) > 1 else 0

        monitor = monitors[index]
        self._log_info(
            "CAPTURE",
            "Selected monitor",
            monitor_index=index,
            left=monitor.get("left"),
            top=monitor.get("top"),
            width=monitor.get("width"),
            height=monitor.get("height"),
        )
        return monitor

    def _capture_once(self, screen_capture: mss, monitor: dict[str, int]) -> None:
        raw = screen_capture.grab(monitor)
        frame = np.array(raw)

        # MSS returns BGRA. Convert to BGR for OpenCV/VLM consistency.
        frame_bgr = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)
        frame_bgr = resize_frame(
            frame_bgr,
            width=self.settings.stored_frame_width,
            height=self.settings.stored_frame_height,
        )

        captured = CapturedFrame(
            frame_id=uuid4().hex,
            frame_bgr=frame_bgr,
            width=frame_bgr.shape[1],
            height=frame_bgr.shape[0],
            monitor_index=self.settings.monitor_index,
            captured_at=time.time(),
        )

        changed, diff_score = self._scene_change_score(frame_bgr)

        with self._lock:
            if self.settings.keep_latest_frame:
                self._latest_frame = captured
            self.frames_captured += 1

        if self.settings.save_debug_frames and self.frames_captured % max(1, int(self.settings.capture_fps * 10)) == 0:
            self._save_debug_frame(captured)

        self._publish_frame_event(captured, changed=changed, diff_score=diff_score)

    def _scene_change_score(self, frame_bgr: np.ndarray) -> Tuple[bool, float]:
        """
        Lightweight frame-difference score.

        This is not a game-event detector. It only tells perception that the image
        changed visually. Profiles/perception decide whether the change matters.
        """

        small = cv2.resize(frame_bgr, (320, 180), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32)

        if self._last_gray_small is None:
            self._last_gray_small = gray
            return True, 1.0

        diff_score = float(np.mean(np.abs(gray - self._last_gray_small)) / 255.0)
        self._last_gray_small = gray

        # Conservative generic threshold. This does not trigger commentary by
        # itself; it only marks metadata for perception.
        return diff_score > 0.18, diff_score

    def _publish_frame_event(self, captured: CapturedFrame, changed: bool, diff_score: float) -> None:
        event = frame_captured(
            source="screen_capture",
            frame_id=captured.frame_id,
            width=captured.width,
            height=captured.height,
            monitor_index=captured.monitor_index,
            changed=changed,
            diff_score=round(diff_score, 4),
        )

        self._publish(event)

    def _save_debug_frame(self, captured: CapturedFrame) -> None:
        if self.settings.screenshots_dir is None:
            return

        path = self.settings.screenshots_dir / f"capture_{int(captured.captured_at)}_{captured.frame_id[:8]}.jpg"
        try:
            cv2.imwrite(str(path), captured.frame_bgr, [cv2.IMWRITE_JPEG_QUALITY, self.settings.jpeg_quality])
            self._log_debug("CAPTURE", "Saved debug frame", path=str(path))
        except Exception as error:  # noqa: BLE001
            self._log_exception("CAPTURE", "Failed to save debug frame", error, path=str(path))

    # ------------------------------------------------------------------
    # Introspection
    # ------------------------------------------------------------------

    def stats(self) -> dict[str, Any]:
        return {
            "frames_captured": self.frames_captured,
            "capture_errors": self.capture_errors,
            "last_error": self.last_error,
            "latest_frame": self.latest_frame_metadata(),
        }

    # ------------------------------------------------------------------
    # Logger/event helpers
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
# Standalone helpers
# ---------------------------------------------------------------------------


def resize_frame(frame_bgr: np.ndarray, width: int, height: int) -> np.ndarray:
    """Resize frame to an exact width/height."""
    return cv2.resize(frame_bgr, (int(width), int(height)), interpolation=cv2.INTER_AREA)


def encode_frame_b64(frame_bgr: np.ndarray, width: int, height: int, jpeg_quality: int = 85) -> str:
    """Resize, JPEG encode, and base64 encode a BGR frame."""

    resized = resize_frame(frame_bgr, width=width, height=height)
    ok, buffer = cv2.imencode(".jpg", resized, [cv2.IMWRITE_JPEG_QUALITY, int(jpeg_quality)])
    if not ok:
        raise RuntimeError("Failed to JPEG-encode frame for VLM.")
    return base64.b64encode(buffer).decode("ascii")


def capture_settings_from_config(config: Any) -> CaptureSettings:
    """Create CaptureSettings from RuntimeConfig."""

    raw = getattr(config, "raw", {}) if hasattr(config, "raw") else {}
    capture = raw.get("capture", {}) if isinstance(raw, dict) else {}

    screenshots_dir = getattr(config, "screenshots_dir", None)
    if screenshots_dir is not None:
        screenshots_dir = Path(screenshots_dir)

    return CaptureSettings(
        enabled=bool(capture.get("enabled", True)),
        monitor_index=int(capture.get("monitor_index", 1)),
        capture_fps=float(capture.get("capture_fps", 6)),
        stored_frame_width=int(capture.get("stored_frame_width", 1280)),
        stored_frame_height=int(capture.get("stored_frame_height", 720)),
        vlm_frame_width=int(capture.get("vlm_frame_width", 960)),
        vlm_frame_height=int(capture.get("vlm_frame_height", 540)),
        jpeg_quality=int(capture.get("jpeg_quality", 85)),
        keep_latest_frame=bool(capture.get("keep_latest_frame", True)),
        save_debug_frames=bool(capture.get("save_debug_frames", False)),
        screenshots_dir=screenshots_dir,
    )


def screen_capture_from_config(
    config: Any,
    event_bus: Optional[object] = None,
    logger: Optional[object] = None,
) -> ScreenCapture:
    """Create ScreenCapture from RuntimeConfig."""

    return ScreenCapture(
        settings=capture_settings_from_config(config),
        event_bus=event_bus,
        logger=logger,
    )


# ---------------------------------------------------------------------------
# Optional smoke test
# ---------------------------------------------------------------------------


if __name__ == "__main__":
    settings = CaptureSettings(capture_fps=2, save_debug_frames=False)
    capture = ScreenCapture(settings)
    capture.start()
    time.sleep(2.0)
    frame = capture.latest_frame()
    capture.stop()

    if frame is None:
        print("No frame captured.")
    else:
        print("Captured frame:", frame.frame_id, frame.width, frame.height, "age", frame.age_seconds())
        print("B64 length:", len(capture.latest_frame_b64_for_vlm() or ""))
