"""Chooses the parser for a file."""

from pathlib import PurePosixPath

from app.ingestion.parsers.base import Parser
from app.ingestion.parsers.docling_parser import DoclingParser
from app.ingestion.parsers.text import PlainTextParser


def parser_for(filename: str) -> Parser:
    """Plain text is read directly; everything else goes through Docling."""
    if PurePosixPath(filename).suffix.lower() == ".txt":
        return PlainTextParser()
    return DoclingParser()
