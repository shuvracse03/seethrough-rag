"""What every parser must provide."""

from pathlib import Path
from typing import Protocol

from app.ingestion.models import ParsedDocument


class ParseError(Exception):
    """A document could not be turned into text. The message is shown to API users."""


class Parser(Protocol):
    """Turns a file into a ParsedDocument."""

    name: str
    version: str

    def parse(self, path: Path, filename: str) -> ParsedDocument:
        """Parse the file at `path`."""
        ...
