"""
AI Commentator v3.0
core/event_bus.py

Purpose:
    Move PipelineEvent objects between modules in a thread-safe way.

Why this exists:
    v3.0 has multiple live subsystems: screen capture, STT, perception, decision,
    LLM generation, and TTS. They should not call each other directly in a messy
    chain. The event bus lets modules publish events and subscribe to the event
    types they care about.

Design goals:
    - Thread-safe publish/subscribe
    - Priority-aware event processing
    - Stale event dropping
    - Clear logging hooks
    - Simple enough to debug while building file-by-file
"""

from __future__ import annotations

from dataclasses import dataclass
from queue import Empty, PriorityQueue
from threading import Event, RLock, Thread
from typing import Callable, Dict, Iterable, List, Optional, Tuple
import itertools
import time

from core.events import EventType, PipelineEvent, Priority


EventHandler = Callable[[PipelineEvent], None]


@dataclass(frozen=True)
class Subscription:
    """A registered event handler."""

    name: str
    event_types: Tuple[EventType, ...]
    handler: EventHandler
    include_stale: bool = False


class EventBus:
    """
    Thread-safe priority event bus for the pipeline.

    Events with higher Priority values are processed first. For events with the
    same priority, older events are processed first. Stale events are dropped by
    default before handlers see them.
    """

    def __init__(self, logger: Optional[object] = None, max_queue_size: int = 0) -> None:
        self.logger = logger
        self._queue: PriorityQueue[Tuple[int, float, int, PipelineEvent]] = PriorityQueue(maxsize=max_queue_size)
        self._subscriptions: List[Subscription] = []
        self._lock = RLock()
        self._stop_event = Event()
        self._worker: Optional[Thread] = None
        self._sequence = itertools.count()

        self._published_count = 0
        self._processed_count = 0
        self._dropped_stale_count = 0
        self._handler_error_count = 0

    # ------------------------------------------------------------------
    # Subscription API
    # ------------------------------------------------------------------

    def subscribe(
        self,
        name: str,
        event_types: EventType | Iterable[EventType],
        handler: EventHandler,
        include_stale: bool = False,
    ) -> None:
        """Subscribe a handler to one or more event types."""

        if isinstance(event_types, EventType):
            normalized_types = (event_types,)
        else:
            normalized_types = tuple(event_types)

        if not normalized_types:
            raise ValueError("Subscription must include at least one event type.")

        subscription = Subscription(
            name=name,
            event_types=normalized_types,
            handler=handler,
            include_stale=include_stale,
        )

        with self._lock:
            self._subscriptions.append(subscription)

        self._log_debug(
            "EVENTBUS",
            "Handler subscribed",
            subscription=name,
            event_types=[event_type.value for event_type in normalized_types],
            include_stale=include_stale,
        )

    def unsubscribe(self, name: str) -> int:
        """Remove subscriptions by name. Returns how many were removed."""

        with self._lock:
            before = len(self._subscriptions)
            self._subscriptions = [sub for sub in self._subscriptions if sub.name != name]
            removed = before - len(self._subscriptions)

        if removed:
            self._log_debug("EVENTBUS", "Handler unsubscribed", subscription=name, removed=removed)

        return removed

    # ------------------------------------------------------------------
    # Publishing API
    # ------------------------------------------------------------------

    def publish(self, event: PipelineEvent) -> None:
        """Publish an event to be handled by the background worker."""

        # PriorityQueue returns the lowest item first, so negate the priority.
        priority_key = -int(event.priority)
        sequence = next(self._sequence)
        self._queue.put((priority_key, event.created_at, sequence, event))
        self._published_count += 1

        self._log_debug(
            "EVENTBUS",
            "Event published",
            event_type=event.event_type.value,
            event_id=event.event_id,
            priority=int(event.priority),
            source=event.source,
        )

    def publish_many(self, events: Iterable[PipelineEvent]) -> None:
        for event in events:
            self.publish(event)

    # ------------------------------------------------------------------
    # Worker lifecycle
    # ------------------------------------------------------------------

    def start(self) -> None:
        """Start background event dispatch."""

        with self._lock:
            if self._worker is not None and self._worker.is_alive():
                return

            self._stop_event.clear()
            self._worker = Thread(target=self._run_loop, name="EventBusWorker", daemon=True)
            self._worker.start()

        self._log_info("EVENTBUS", "Event bus started")

    def stop(self, timeout: float = 5.0, drain: bool = False) -> None:
        """
        Stop background event dispatch.

        If drain is True, the worker will continue until the queue is empty or the
        timeout expires. If drain is False, it stops as soon as possible.
        """

        if drain:
            deadline = time.time() + timeout
            while not self._queue.empty() and time.time() < deadline:
                time.sleep(0.02)

        self._stop_event.set()

        worker = self._worker
        if worker is not None and worker.is_alive():
            worker.join(timeout=timeout)

        self._log_info("EVENTBUS", "Event bus stopped", stats=self.stats())

    def process_once(self, timeout: float = 0.0) -> bool:
        """
        Process a single queued event.

        Useful for tests or for a future manual orchestrator loop. Returns True
        if an event was processed, False if no event was available.
        """

        try:
            _, _, _, event = self._queue.get(timeout=timeout)
        except Empty:
            return False

        try:
            self._dispatch(event)
        finally:
            self._queue.task_done()

        return True

    def join(self, timeout: Optional[float] = None) -> None:
        """Block until all currently queued events are marked done."""
        # PriorityQueue.join has no timeout, so only use it when no timeout is requested.
        if timeout is None:
            self._queue.join()
            return

        deadline = time.time() + timeout
        while self.pending_count() > 0 and time.time() < deadline:
            time.sleep(0.02)

    # ------------------------------------------------------------------
    # Introspection
    # ------------------------------------------------------------------

    def pending_count(self) -> int:
        return self._queue.qsize()

    def subscription_count(self) -> int:
        with self._lock:
            return len(self._subscriptions)

    def stats(self) -> Dict[str, int]:
        return {
            "published": self._published_count,
            "processed": self._processed_count,
            "dropped_stale": self._dropped_stale_count,
            "handler_errors": self._handler_error_count,
            "pending": self.pending_count(),
            "subscriptions": self.subscription_count(),
        }

    # ------------------------------------------------------------------
    # Internal dispatch
    # ------------------------------------------------------------------

    def _run_loop(self) -> None:
        while not self._stop_event.is_set():
            self.process_once(timeout=0.1)

    def _dispatch(self, event: PipelineEvent) -> None:
        if event.is_stale():
            self._dropped_stale_count += 1
            self._log_debug(
                "EVENTBUS",
                "Dropped stale event before dispatch",
                event_type=event.event_type.value,
                event_id=event.event_id,
                age_seconds=round(event.age_seconds(), 3),
                stale_after_seconds=event.stale_after_seconds,
            )
            self._metric("event_dropped_stale", **event.to_dict())
            return

        handlers = self._matching_subscriptions(event)
        self._processed_count += 1

        self._log_debug(
            "EVENTBUS",
            "Dispatching event",
            event_type=event.event_type.value,
            event_id=event.event_id,
            handler_count=len(handlers),
            priority=int(event.priority),
        )

        self._metric(
            "event_dispatched",
            event_type=event.event_type.value,
            event_id=event.event_id,
            priority=int(event.priority),
            source=event.source,
            handler_count=len(handlers),
            age_seconds=round(event.age_seconds(), 3),
        )

        for subscription in handlers:
            if event.is_stale() and not subscription.include_stale:
                self._dropped_stale_count += 1
                self._log_debug(
                    "EVENTBUS",
                    "Dropped stale event before handler",
                    event_type=event.event_type.value,
                    event_id=event.event_id,
                    handler=subscription.name,
                )
                continue

            try:
                subscription.handler(event)
            except Exception as error:  # noqa: BLE001 - pipeline must survive handler failures
                self._handler_error_count += 1
                self._log_exception(
                    "EVENTBUS",
                    "Event handler failed",
                    error,
                    handler=subscription.name,
                    event_type=event.event_type.value,
                    event_id=event.event_id,
                )

    def _matching_subscriptions(self, event: PipelineEvent) -> List[Subscription]:
        with self._lock:
            return [sub for sub in self._subscriptions if event.event_type in sub.event_types]

    # ------------------------------------------------------------------
    # Logger compatibility helpers
    # ------------------------------------------------------------------

    def _log_debug(self, component: str, message: str, **fields: object) -> None:
        if self.logger is not None and hasattr(self.logger, "debug"):
            self.logger.debug(component, message, **fields)

    def _log_info(self, component: str, message: str, **fields: object) -> None:
        if self.logger is not None and hasattr(self.logger, "info"):
            self.logger.info(component, message, **fields)

    def _log_exception(self, component: str, message: str, error: BaseException, **fields: object) -> None:
        if self.logger is not None and hasattr(self.logger, "exception"):
            self.logger.exception(component, message, error, **fields)
        else:
            raise error

    def _metric(self, event_name: str, **fields: object) -> None:
        if self.logger is not None and hasattr(self.logger, "metric"):
            self.logger.metric(event_name, **fields)


# ---------------------------------------------------------------------------
# Optional smoke test
# ---------------------------------------------------------------------------


if __name__ == "__main__":
    from core.events import speech_finalized, user_intent_detected, UserIntent

    bus = EventBus()

    def print_speech(event: PipelineEvent) -> None:
        print("speech handler:", event.to_dict())

    def create_intent(event: PipelineEvent) -> None:
        intent_event = user_intent_detected(
            UserIntent.DIRECT_CHARACTER_ADDRESS,
            text=event.payload.get("corrected_text", ""),
            priority=Priority.USEFUL_ADVICE,
        )
        bus.publish(intent_event)

    def print_intent(event: PipelineEvent) -> None:
        print("intent handler:", event.to_dict())

    bus.subscribe("print_speech", EventType.SPEECH_FINALIZED, print_speech)
    bus.subscribe("speech_to_intent", EventType.SPEECH_FINALIZED, create_intent)
    bus.subscribe("print_intent", EventType.USER_INTENT_DETECTED, print_intent)

    bus.start()
    bus.publish(speech_finalized("Jinx, what do you see?"))
    time.sleep(0.2)
    bus.stop(drain=True)
    print("stats:", bus.stats())
