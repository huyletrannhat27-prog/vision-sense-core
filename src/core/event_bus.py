"""Core Observer-pattern EventBus for decoupled module communication."""

from collections import defaultdict
import logging
from threading import RLock
from typing import Any, Callable, DefaultDict, List, Optional

EventCallback = Callable[[Any], None]

logger = logging.getLogger(__name__)


class EventBus:
    """Thread-safe Observer event bus for decoupling core pipeline and extensions.

    Allows external modules (e.g., voice feedback, alert dispatchers, loggers)
    to subscribe to pipeline events without modifying camera or detector code.
    """

    def __init__(self) -> None:
        self._subscribers: DefaultDict[str, List[EventCallback]] = defaultdict(list)
        self._lock = RLock()

    def subscribe(self, event_name: str, callback: EventCallback) -> None:
        """Register a callback function for a given event name.

        Args:
            event_name: Identifier of the event to listen for.
            callback: Callable invoked with the event payload when emitted.

        Raises:
            ValueError: If ``event_name`` is empty or ``callback`` is not callable.
        """
        if not isinstance(event_name, str) or not event_name.strip():
            raise ValueError("event_name must be a non-empty string.")
        if not callable(callback):
            raise ValueError("callback must be callable.")

        with self._lock:
            callbacks = self._subscribers[event_name]
            if callback not in callbacks:
                callbacks.append(callback)

    def unsubscribe(self, event_name: str, callback: EventCallback) -> None:
        """Remove a previously registered callback from an event.

        Args:
            event_name: Identifier of the event.
            callback: Callback reference to remove.
        """
        with self._lock:
            callbacks = self._subscribers.get(event_name)
            if not callbacks:
                return
            try:
                callbacks.remove(callback)
            except ValueError:
                return
            if not callbacks:
                del self._subscribers[event_name]

    def emit(self, event_name: str, data: Any = None) -> None:
        """Publish an event and notify all subscribed callbacks.

        Exceptions raised by individual subscribers are logged and isolated
        so that remaining subscribers and the caller are not disrupted.

        Args:
            event_name: Identifier of the event being emitted.
            data: Optional payload passed to each subscriber callback.
        """
        with self._lock:
            callbacks = list(self._subscribers.get(event_name, ()))

        for callback in callbacks:
            try:
                callback(data)
            except Exception:
                logger.exception(
                    "Unhandled exception in subscriber %r for event %r",
                    callback,
                    event_name,
                )

    def clear(self, event_name: Optional[str] = None) -> None:
        """Remove subscribers for a specific event, or all events if None."""
        with self._lock:
            if event_name is None:
                self._subscribers.clear()
            else:
                self._subscribers.pop(event_name, None)
