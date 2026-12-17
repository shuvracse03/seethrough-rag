"""Errors that the API turns into HTTP responses."""


class AppError(Exception):
    """Base class for errors that map to an HTTP response."""

    status_code = 400

    def __init__(self, message: str, **details: object) -> None:
        """`details` are added to the JSON response next to the message."""
        super().__init__(message)
        self.message = message
        self.details = details


class InvalidConfigError(AppError):
    """A pipeline setting is unknown or out of range (422)."""

    status_code = 422


class NotFoundError(AppError):
    """The requested object does not exist (404)."""

    status_code = 404


class ConflictError(AppError):
    """The request clashes with the current state (409)."""

    status_code = 409


class FileTooLargeError(AppError):
    """The upload is over the size limit (413)."""

    status_code = 413


class UnsupportedFileError(AppError):
    """The file type is not accepted, or the content does not match it (415)."""

    status_code = 415


class UpstreamError(AppError):
    """A model server the request depends on failed (502)."""

    status_code = 502
