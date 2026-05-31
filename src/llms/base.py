from abc import ABC, abstractmethod


class LLMClient(ABC):
    name: str

    @abstractmethod
    def complete(self, system: str, user: str) -> str:
        """Single-shot completion. Returns model text."""
