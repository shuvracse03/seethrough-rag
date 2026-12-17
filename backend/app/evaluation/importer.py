"""Read dataset questions from a JSONL or CSV file.

JSONL: one JSON object per line with the fields of `DatasetItemIn`.
CSV: a header row with the same names; several documents are separated by `;`
and several passages by `||`.
"""

import csv
import io
import json

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from app.core.exceptions import InvalidConfigError

SEPARATORS = {"relevant_documents": ";", "relevant_passages": "||"}


class DatasetItemIn(BaseModel):
    """One question with what a good result looks like."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    question: str = Field(min_length=1, max_length=4000)
    reference_answer: str | None = Field(None, max_length=4000)
    relevant_documents: list[str] = Field(default_factory=list, max_length=50)
    relevant_passages: list[str] = Field(default_factory=list, max_length=20)
    answerable: bool = True  # false: the documents do not hold the answer
    question_type: str | None = Field(None, max_length=50)
    difficulty: str | None = Field(None, max_length=20)
    metadata: dict = Field(default_factory=dict)

    @model_validator(mode="after")
    def check(self):
        """Ground truth must not contradict itself."""
        if any(not p.strip() for p in [*self.relevant_documents, *self.relevant_passages]):
            raise ValueError("relevant documents and passages cannot be empty")
        if not self.answerable and (self.relevant_documents or self.relevant_passages):
            raise ValueError("an unanswerable question cannot have relevant documents")
        return self


def parse_file(filename: str, content: bytes) -> list[DatasetItemIn]:
    """Every row of the file, or an error naming the bad lines (nothing is half imported)."""
    try:
        text = content.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise InvalidConfigError("The file must be UTF-8 text") from exc
    if filename.lower().endswith(".csv"):
        rows = _csv_rows(text)
    elif filename.lower().endswith((".jsonl", ".ndjson")):
        rows = _jsonl_rows(text)
    else:
        raise InvalidConfigError("Import a .jsonl or .csv file")

    items, errors = [], []
    for line, row in rows:
        try:
            if isinstance(row, str):
                raise ValueError(row)
            items.append(DatasetItemIn.model_validate(row))
        except (ValidationError, ValueError) as exc:
            errors.append({"line": line, "message": str(exc)[:300]})
    if errors:
        raise InvalidConfigError("Nothing was imported: some lines are invalid", errors=errors[:20])
    if not items:
        raise InvalidConfigError("The file has no questions")
    return items


def _jsonl_rows(text: str):
    """(line number, object) pairs; an unreadable line gives a message instead."""
    for number, line in enumerate(text.splitlines(), start=1):
        if line.strip():
            try:
                yield number, json.loads(line)
            except json.JSONDecodeError:
                yield number, "not valid JSON"


def _csv_rows(text: str):
    """(line number, object) pairs. Empty cells are treated as not given."""
    reader = csv.DictReader(io.StringIO(text))
    try:
        for row in reader:
            values = {key: value for key, value in row.items() if value not in (None, "")}
            for name, separator in SEPARATORS.items():
                if name in values:
                    values[name] = [v for v in values[name].split(separator) if v.strip()]
            yield reader.line_num, values
    except csv.Error as exc:
        yield reader.line_num, f"unreadable CSV: {exc}"
