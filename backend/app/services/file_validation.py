"""Checks on uploaded files, before they are accepted."""

from pathlib import PurePosixPath

from app.core.exceptions import UnsupportedFileError

# extension -> (MIME type, required leading bytes; None means "must look like text")
ALLOWED_TYPES: dict[str, tuple[str, bytes | None]] = {
    ".pdf": ("application/pdf", b"%PDF-"),
    ".docx": ("application/vnd.openxmlformats-officedocument.wordprocessingml.document", b"PK"),
    ".pptx": ("application/vnd.openxmlformats-officedocument.presentationml.presentation", b"PK"),
    ".xlsx": ("application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", b"PK"),
    ".csv": ("text/csv", None),
    ".txt": ("text/plain", None),
    ".md": ("text/markdown", None),
    ".html": ("text/html", None),
    ".htm": ("text/html", None),
}


def clean_filename(raw: str | None) -> str:
    """Drop any directory part and control characters. Used for display only."""
    name = PurePosixPath((raw or "").replace("\\", "/")).name
    name = "".join(ch for ch in name if ch.isprintable()).strip()
    if not name or name in {".", ".."}:
        raise UnsupportedFileError("A filename is required")
    if len(name) > 255:
        raise UnsupportedFileError("Filename is longer than 255 characters")
    return name


def mime_type_for(filename: str) -> str:
    """MIME type for the filename's extension; rejects unsupported types."""
    suffix = PurePosixPath(filename).suffix.lower()
    if suffix not in ALLOWED_TYPES:
        raise UnsupportedFileError("Unsupported file type", allowed=sorted(ALLOWED_TYPES))
    return ALLOWED_TYPES[suffix][0]


def check_content(filename: str, head: bytes) -> None:
    """Reject empty files and files whose content contradicts the extension."""
    magic = ALLOWED_TYPES[PurePosixPath(filename).suffix.lower()][1]
    # UTF-16 text legitimately contains NUL bytes; it is identified by its BOM.
    is_utf16 = head.startswith((b"\xff\xfe", b"\xfe\xff"))
    valid = head.startswith(magic) if magic else (is_utf16 or b"\x00" not in head)
    if not head or not valid:
        raise UnsupportedFileError("File is empty or its content does not match its extension")
