"""Grouping blocks into document sections (used by layout and parent-child chunking)."""

from app.ingestion.chunkers.base import SourceText


def sections(source: SourceText, respect_headings: bool = True) -> list[list[int]]:
    """Return the block indexes of each section.

    A new section starts when the heading path changes, or when a new slide or
    sheet starts. A heading with no text of its own stays with what follows it.
    """
    groups: list[list[int]] = []
    current: list[int] = []
    for index in range(len(source.blocks)):
        if current and _starts_new_section(source, current, index, respect_headings):
            groups.append(current)
            current = []
        current.append(index)
    if current:
        groups.append(current)
    return groups


def _starts_new_section(
    source: SourceText, current: list[int], index: int, respect_headings: bool
) -> bool:
    """Should the block at `index` open a new section after the `current` one?"""
    block = source.blocks[index]
    previous = source.blocks[current[-1]]

    if source.page_is_unit and block.page != previous.page:
        return True

    heading_changed = block.headings != previous.headings
    current_has_text = any(source.blocks[i].type != "heading" for i in current)
    return respect_headings and heading_changed and current_has_text
