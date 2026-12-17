"""Normalized representation shared by parsers and chunkers."""

from typing import Literal

from pydantic import BaseModel, Field

BlockType = Literal["heading", "paragraph", "list_item", "table", "code", "caption"]


class Block(BaseModel):
    """One element of a document: a paragraph, heading, table and so on."""

    type: BlockType
    text: str
    page: int | None = None
    headings: list[str] = Field(default_factory=list)  # section path, outermost first


class ParsedDocument(BaseModel):
    """A parser's output: the document as an ordered list of blocks."""

    parser_name: str
    parser_version: str
    blocks: list[Block]
    warnings: list[str] = Field(default_factory=list)
    title: str | None = None  # only when the file itself marks one
    page_is_unit: bool = False  # pages are slides or sheets, never to be merged
