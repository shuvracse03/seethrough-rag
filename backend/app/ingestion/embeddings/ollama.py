"""Embeddings from a local Ollama server."""

import httpx

from app.ingestion.embeddings.base import EmbeddingError


class OllamaEmbedding:
    """nomic-embed-text through Ollama, with the task prefixes the model was trained on."""

    document_prefix = "search_document: "
    query_prefix = "search_query: "

    def __init__(self, base_url: str, name: str, dimensions: int, batch_size: int = 32) -> None:
        """`dimensions` is the vector length the model must return."""
        self.base_url = base_url.rstrip("/")
        self.name = name
        self.dimensions = dimensions
        self.batch_size = batch_size

    def _request(self, method: str, path: str, **kwargs) -> dict:
        """Call Ollama and report any problem as EmbeddingError."""
        try:
            response = httpx.request(method, self.base_url + path, **kwargs)
        except httpx.HTTPError as exc:
            raise EmbeddingError(f"Could not reach Ollama at {self.base_url}") from exc
        if response.is_error:
            raise EmbeddingError(f"Ollama returned {response.status_code}: {response.text[:200]}")
        return response.json()

    def revision(self) -> str:
        """Digest of the installed model; also proves that it is installed."""
        wanted = self.name if ":" in self.name else f"{self.name}:latest"
        for model in self._request("GET", "/api/tags", timeout=10)["models"]:
            if model["name"] == wanted:
                return model["digest"]
        raise EmbeddingError(f"Model {self.name} is not installed; run: ollama pull {self.name}")

    def _embed(self, texts: list[str]) -> list[list[float]]:
        """Embed texts in batches and check the result."""
        vectors: list[list[float]] = []
        for start in range(0, len(texts), self.batch_size):
            batch = texts[start : start + self.batch_size]
            body = {"model": self.name, "input": batch, "truncate": False}
            result = self._request("POST", "/api/embed", json=body, timeout=300)["embeddings"]
            if len(result) != len(batch) or any(len(v) != self.dimensions for v in result):
                raise EmbeddingError(f"Expected {len(batch)} vectors of size {self.dimensions}")
            vectors += result
        return vectors

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed chunk texts, with the document prefix."""
        return self._embed([self.document_prefix + text for text in texts])

    def embed_query(self, text: str) -> list[float]:
        """Embed a query, with the query prefix."""
        return self._embed([self.query_prefix + text])[0]
