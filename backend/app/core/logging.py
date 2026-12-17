"""Logging setup."""

import logging


def configure_logging(level: str) -> None:
    """Log to the console at the given level."""
    logging.basicConfig(level=level, format="%(asctime)s %(levelname)s %(name)s %(message)s")
