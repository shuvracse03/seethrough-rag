"""Contextual headers: tell the embedding where a chunk comes from."""

import re
from pathlib import PurePosixPath
from typing import Any, Literal

from pydantic import Field, field_validator

from app.ingestion import tokenizer
from app.ingestion.chunkers.base import ChunkContext, ChunkParams, SourceText

MAX_HEADER_TOKENS = 200
_FIELD = re.compile(r"\{(title|headings|filename)\}")


class ContextualHeaderParams(ChunkParams):
    """Settings of the `contextual_header` strategy."""

    base_strategy: Literal["fixed", "recursive", "sentence", "layout", "semantic"] = "recursive"
    base_parameters: dict[str, Any] = Field(
        default_factory=dict, description="Length, overlap and other settings of the base"
    )
    header_template: str = Field(
        "{title}\n{headings}", max_length=500, description="{title}, {headings}, {filename}"
    )

    @field_validator("header_template")
    @classmethod
    def known_fields_only(cls, value: str) -> str:
        """Allow only the three placeholders in the template."""
        if re.search(r"[{}]", _FIELD.sub("", value)):
            raise ValueError("only {title}, {headings} and {filename} are allowed")
        return value


def header_for(
    source: SourceText, headings: list[str], template: str, context: ChunkContext
) -> str:
    """The text put in front of a chunk for embedding; the chunk itself is not changed."""
    title = source.title or PurePosixPath(context.filename).stem
    path = [h for h in headings if h != title]
    values = {"title": title, "headings": " > ".join(path), "filename": context.filename}
    filled = _FIELD.sub(lambda match: values[match[1]], template)
    header = "\n".join(line for line in filled.splitlines() if line.strip())
    _, offsets = tokenizer.encode(header)
    if len(offsets) > MAX_HEADER_TOKENS:
        header = header[: offsets[MAX_HEADER_TOKENS - 1][1]]
    return header
