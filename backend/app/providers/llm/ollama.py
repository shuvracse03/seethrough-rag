"""Language model calls to a local Ollama server."""

import json

import httpx

from app.providers.llm.base import Completion, LLMError


class OllamaChat:
    """Minimal structured-output chat client; the full LLM gateway comes with generation."""

    def __init__(self, base_url: str, timeout: float = 600) -> None:
        """`timeout` is in seconds; CPU generation is slow."""
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def _request(self, method: str, path: str, timeout: float, **kwargs) -> dict:
        """Call Ollama and report any problem as LLMError."""
        try:
            response = httpx.request(method, self.base_url + path, timeout=timeout, **kwargs)
        except httpx.HTTPError as exc:
            raise LLMError(f"Ollama request failed ({type(exc).__name__})") from exc
        if response.is_error:
            raise LLMError(f"Ollama returned {response.status_code}: {response.text[:200]}")
        return response.json()

    def revision(self, model: str) -> str:
        """Digest of the installed model."""
        wanted = model if ":" in model else f"{model}:latest"
        for item in self._request("GET", "/api/tags", timeout=10)["models"]:
            if item["name"] == wanted:
                return item["digest"]
        raise LLMError(f"Model {model} is not installed; run: ollama pull {model}")

    def generate_json(self, model: str, system: str, user: str, schema: dict) -> dict:
        """Run one deterministic chat request and parse its JSON answer."""
        body = {
            "model": model,
            "stream": False,
            "format": schema,
            "options": {"temperature": 0, "seed": 0, "num_ctx": 8192, "num_predict": 4096},
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        }
        result = self._request("POST", "/api/chat", timeout=self.timeout, json=body)
        if result.get("done_reason") == "length":
            raise LLMError("The model's answer was cut off; use a smaller passage_size")
        try:
            return json.loads(result["message"]["content"])
        except (KeyError, json.JSONDecodeError) as exc:
            raise LLMError("The model did not return valid JSON") from exc

    def generate(
        self, model: str, system: str, user: str, temperature: float, max_output_tokens: int
    ) -> Completion:
        """Run one chat request and return the text answer with token counts."""
        body = {
            "model": model,
            "stream": False,
            # num_ctx must hold prompt and answer, or Ollama silently drops the start.
            "options": {
                "temperature": temperature,
                "seed": 0,
                "num_ctx": 8192,
                "num_predict": max_output_tokens,
            },
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        }
        result = self._request("POST", "/api/chat", timeout=self.timeout, json=body)
        try:
            text = result["message"]["content"].strip()
        except KeyError as exc:
            raise LLMError("Ollama returned no answer") from exc
        return Completion(
            text=text,
            input_tokens=result.get("prompt_eval_count", 0),
            output_tokens=result.get("eval_count", 0),
            finish_reason=result.get("done_reason", "stop"),
        )
