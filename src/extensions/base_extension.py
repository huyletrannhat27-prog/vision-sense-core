"""Base interface for pluggable EventBus extensions (voice, alerts, etc.)."""

from abc import ABC, abstractmethod

from src.core.event_bus import EventBus


class BaseExtension(ABC):
    """Abstract base class for modules subscribing to pipeline events."""

    @abstractmethod
    def register(self, event_bus: EventBus) -> None:
        """Subscribe extension handlers to events on the provided EventBus."""
