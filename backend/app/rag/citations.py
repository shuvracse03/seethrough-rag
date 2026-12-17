"""Turn the [n] markers in an answer back into the chunks they refer to."""

import re

from app.rag.context_builder import Source
from app.rag.prompt import ABSTAIN_ANSWER

# Matches [1], [1, 2] and [source 1].
_MARKER = re.compile(r"\[\s*(?:sources?\s*)?(\d+(?:\s*,\s*\d+)*)\s*\]", re.IGNORECASE)


def cited_numbers(answer: str) -> list[int]:
    """The source numbers cited in the answer, in order of first appearance."""
    numbers = [int(number) for group in _MARKER.findall(answer) for number in group.split(",")]
    return list(dict.fromkeys(numbers))


def is_abstention(answer: str) -> bool:
    """True if the model said that the sources do not answer the question."""

    def simplify(text: str) -> str:
        """Ignore case, curly apostrophes and punctuation when comparing."""
        return re.sub(r"[^a-z ]", "", text.lower()).strip()

    return simplify(answer).startswith(simplify(ABSTAIN_ANSWER))


def resolve_citations(answer: str, sources: list[Source]) -> tuple[list[dict], list[str]]:
    """Citations for the answer, plus warnings about anything suspicious in them."""
    by_number = {source.number: source for source in sources}
    citations, warnings = [], []
    for number in cited_numbers(answer):
        source = by_number.get(number)
        if source is None:
            warnings.append(f"The answer cites [{number}], which is not one of the sources")
            continue
        chunk = source.candidate.chunk
        pages = sorted({page for part in source.chunks for page in part.meta.get("pages") or []})
        citations.append(
            {
                "number": number,
                "chunk_id": str(chunk.id),
                "document_id": str(chunk.document_id),
                "document_name": source.document_name,
                "page": pages[0] if pages else None,
                "pages": pages,
            }
        )
    if not citations:
        warnings.append("The answer cites no source")
    return citations, warnings
