"""Contextual compression: keep only the sentences that relate to the question.

Sentences are compared to the question by embedding similarity and kept word for
word, so citations still quote the document. A dropped sentence may have held an
exception or condition, which is why compression is off by default.
"""

import math
import re

import numpy as np

from app.ingestion.embeddings.base import EmbeddingModel

# A new sentence starts after . ! ? followed by a space, or on a new line.
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+|\n+")


def compress(
    text: str, query_vector: list[float], embedder: EmbeddingModel, keep_ratio: float
) -> str:
    """The most relevant share of the text's sentences, in their original order."""
    # Removing rows would break a table, so tables are left whole.
    if any(line.lstrip().startswith("|") for line in text.splitlines()):
        return text
    sentences = [s.strip() for s in _SENTENCE_END.split(text) if s.strip()]
    keep = max(1, math.ceil(len(sentences) * keep_ratio))
    if keep >= len(sentences):
        return text

    vectors = np.array(embedder.embed_documents(sentences), dtype=float)
    query = np.array(query_vector, dtype=float)
    similarity = vectors @ query / (np.linalg.norm(vectors, axis=1) * np.linalg.norm(query))
    best = sorted(np.argsort(-similarity)[:keep])
    return " ".join(sentences[i] for i in best)
