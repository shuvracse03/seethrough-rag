"""The record of what a query run did, step by step."""

import time
from contextlib import contextmanager
from dataclasses import dataclass, field


@dataclass
class Trace:
    """Timing and details of each step, plus totals over all language model calls."""

    stages: list[dict] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    input_tokens: int = 0
    output_tokens: int = 0

    @contextmanager
    def stage(self, name: str):
        """Time the enclosed block. The block may add details to the yielded dict."""
        details: dict = {}
        started = time.perf_counter()
        try:
            yield details
        except Exception as exc:
            details["error"] = str(exc)
            raise
        finally:
            duration = round((time.perf_counter() - started) * 1000)
            self.stages.append({"name": name, "duration_ms": duration, "details": details})

    def add_tokens(self, input_tokens: int, output_tokens: int) -> None:
        """Count the tokens of one language model call."""
        self.input_tokens += input_tokens
        self.output_tokens += output_tokens
