"""Token counting with the same WordPiece vocabulary that nomic-embed-text uses."""

from functools import lru_cache
from pathlib import Path

from tokenizers import Tokenizer

_ASSET = Path(__file__).parent / "assets" / "nomic-tokenizer.json"


@lru_cache
def _tokenizer() -> Tokenizer:
    """Load the tokenizer once, with truncation and padding off."""
    tokenizer = Tokenizer.from_file(str(_ASSET))
    tokenizer.no_truncation()
    tokenizer.no_padding()
    return tokenizer


def encode(text: str) -> tuple[list[str], list[tuple[int, int]]]:
    """Tokens and their (start, end) character offsets, without [CLS]/[SEP]."""
    encoding = _tokenizer().encode(text, add_special_tokens=False)
    return encoding.tokens, encoding.offsets


def count_tokens(text: str) -> int:
    """Number of tokens in a text."""
    return len(_tokenizer().encode(text, add_special_tokens=False).ids)
