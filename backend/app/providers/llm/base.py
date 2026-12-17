"""What every language model provider must offer."""

from dataclasses import dataclass
from typing import Protocol


class LLMError(Exception):
    """The language model call failed. The message is shown to API users."""


@dataclass
class Completion:
    """A model's text answer with what it cost."""

    text: str
    input_tokens: int
    output_tokens: int
    finish_reason: str  # "stop", or "length" if the answer was cut off


class ChatModel(Protocol):
    """A language model that answers in JSON."""

    def revision(self, model: str) -> str:
        """Identifier of the exact model version."""
        ...

    def generate_json(self, model: str, system: str, user: str, schema: dict) -> dict:
        """Ask a question; the answer follows the given JSON schema."""
        ...

    def generate(
        self, model: str, system: str, user: str, temperature: float, max_output_tokens: int
    ) -> Completion:
        """Answer in free text."""
        ...
