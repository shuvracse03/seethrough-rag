"""Parser for plain text files."""

import re
from pathlib import Path

from app.ingestion.models import Block, ParsedDocument
from app.ingestion.parsers.base import ParseError


def decode_text(data: bytes) -> tuple[str, list[str]]:
    """Decode bytes to text; returns the text and any warnings."""
    if data.startswith((b"\xff\xfe", b"\xfe\xff")):
        return data.decode("utf-16"), []
    try:
        return data.decode("utf-8-sig"), []
    except UnicodeDecodeError:
        return data.decode("cp1252", errors="replace"), ["Not valid UTF-8; decoded as Windows-1252"]


class PlainTextParser:
    """Treats blank lines as paragraph breaks."""

    name = "plaintext"
    version = "1"

    def parse(self, path: Path, filename: str) -> ParsedDocument:
        """Read a text file into paragraph blocks."""
        text, warnings = decode_text(path.read_bytes())
        text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\x00", "")
        blocks = [
            Block(type="paragraph", text=part.strip())
            for part in re.split(r"\n\s*\n", text)
            if part.strip()
        ]
        if not blocks:
            raise ParseError("The document contains no text")
        return ParsedDocument(
            parser_name=self.name, parser_version=self.version, blocks=blocks, warnings=warnings
        )
