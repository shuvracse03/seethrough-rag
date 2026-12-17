"""Storage of the uploaded original files on the local disk."""

import hashlib
import shutil
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

from app.core.exceptions import FileTooLargeError

_CHUNK = 1024 * 1024


@dataclass(frozen=True)
class StoredFile:
    """What is known about a file after saving it."""

    key: str
    size: int
    checksum: str
    head: bytes


class LocalStorage:
    """Stores originals under root. Keys are built from UUIDs, never from user filenames."""

    def __init__(self, root: Path) -> None:
        """`root` is the folder that holds all files."""
        self.root = root.resolve()

    def path(self, key: str) -> Path:
        """Full path of a stored file; refuses keys that point outside the root."""
        path = (self.root / key).resolve()
        if not path.is_relative_to(self.root):
            raise ValueError("storage key escapes the storage root")
        return path

    def save(
        self, stream: BinaryIO, collection_id: uuid.UUID, document_id: uuid.UUID, max_bytes: int
    ) -> StoredFile:
        """Stream an upload to disk, hashing it and enforcing the size limit."""
        key = f"{collection_id}/{document_id}"
        target = self.path(key)
        target.parent.mkdir(parents=True, exist_ok=True)
        digest, size, head = hashlib.sha256(), 0, b""
        try:
            with target.open("xb") as out:
                while block := stream.read(_CHUNK):
                    size += len(block)
                    if size > max_bytes:
                        raise FileTooLargeError(
                            "File exceeds the upload limit", max_bytes=max_bytes
                        )
                    head = head or block[:8192]
                    digest.update(block)
                    out.write(block)
        except BaseException:
            target.unlink(missing_ok=True)
            raise
        return StoredFile(key, size, digest.hexdigest(), head)

    def checksum(self, key: str) -> str:
        """SHA-256 of a stored file."""
        with self.path(key).open("rb") as handle:
            return hashlib.file_digest(handle, "sha256").hexdigest()

    def delete(self, key: str) -> None:
        """Remove one file, if it exists."""
        self.path(key).unlink(missing_ok=True)

    def delete_collection(self, collection_id: uuid.UUID) -> None:
        """Remove all files of a collection."""
        shutil.rmtree(self.path(str(collection_id)), ignore_errors=True)
