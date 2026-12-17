"""Docling adapter. Docling is imported lazily: it is large and only the worker needs it."""

from functools import lru_cache
from importlib.metadata import version
from pathlib import Path

from app.ingestion.models import Block, ParsedDocument
from app.ingestion.parsers.base import ParseError

_TYPES = {
    "title": "heading",
    "section_header": "heading",
    "list_item": "list_item",
    "table": "table",
    "document_index": "table",
    "code": "code",
    "caption": "caption",
}


def compact_table(markdown: str) -> str:
    """Remove the column padding of a Markdown table; it only wastes tokens."""
    lines = []
    for line in markdown.splitlines():
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        if all(cell and set(cell) <= set("-:") for cell in cells):
            cells = ["---"] * len(cells)  # the rule under the header row
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


@lru_cache
def _converter():
    """Docling's converter; creating it is slow, so it is kept."""
    from docling.document_converter import DocumentConverter

    return DocumentConverter()


class DoclingParser:
    """Parser for PDF, Office, HTML, Markdown and CSV files."""

    name = "docling"

    @property
    def version(self) -> str:
        """Docling's version plus our own output version."""
        return f"{version('docling')}+3"  # bump the suffix when the output changes

    def parse(self, path: Path, filename: str) -> ParsedDocument:
        """Convert the file and map Docling's items to blocks."""
        from docling.datamodel.base_models import ConversionStatus, DocumentStream

        # Stored files have no extension, so pass the original name for format detection.
        data = path.read_bytes()
        if filename.lower().endswith(".htm"):
            filename += "l"
        try:
            from io import BytesIO

            result = _converter().convert(DocumentStream(name=filename, stream=BytesIO(data)))
        except Exception as exc:
            raise ParseError(f"Docling could not parse the file ({type(exc).__name__})") from exc

        document = result.document
        blocks: list[Block] = []
        title = None
        stack: list[tuple[int, str]] = []  # (heading level, text)
        for item, _ in document.iterate_items():
            label = getattr(item, "label", None)
            label = getattr(label, "value", "")
            if label == "table":
                text = compact_table(item.export_to_markdown(document))
            else:
                text = getattr(item, "text", "")
            text = (text or "").replace("\x00", "").strip()
            if not text:
                continue
            kind = _TYPES.get(label, "paragraph")
            if label == "title" and title is None:
                title = text
            if kind == "heading":
                level = 0 if label == "title" else getattr(item, "level", 1)
                while stack and stack[-1][0] >= level:
                    stack.pop()
                stack.append((level, text))
            provenance = getattr(item, "prov", None)
            blocks.append(
                Block(
                    type=kind,
                    text=text,
                    page=provenance[0].page_no if provenance else None,
                    headings=[heading for _, heading in stack],
                )
            )
        if not blocks:
            raise ParseError("No text could be extracted from the document")
        warnings = [error.error_message for error in result.errors]
        if result.status != ConversionStatus.SUCCESS:
            warnings.append(f"Docling reported {result.status.value}")
        return ParsedDocument(
            parser_name=self.name,
            parser_version=self.version,
            blocks=blocks,
            warnings=warnings,
            title=title,
            page_is_unit=filename.lower().endswith((".pptx", ".xlsx")),
        )
