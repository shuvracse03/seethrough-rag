"""Read a saved run's trace into what each stage of the Playground shows.

Plain functions on the API's JSON, with no Streamlit, so they are easy to test.
"""

# Why the backend says reranking rejected a chunk.
RERANK_REJECTIONS = ("not in top_k after reranking", "rerank score below threshold")

TRANSFORMATIONS = {"rewrite": "Rewrite", "multi_query": "Multi-query", "hyde": "HyDE"}


def stages_named(trace: dict, name: str) -> list[dict]:
    """Every stage with this name, in the order they ran."""
    return [stage for stage in trace["stages"] if stage["name"] == name]


def details_of(trace: dict, name: str) -> dict:
    """The details of the first stage with this name, or nothing."""
    found = stages_named(trace, name)
    return found[0]["details"] if found else {}


def is_reranked(trace: dict) -> bool:
    return bool(stages_named(trace, "reranking"))


def search_queries(trace: dict) -> list[dict]:
    """Each query that was searched for, with what it found."""
    return details_of(trace, "retrieval").get("queries", [])


def before_reranking(trace: dict) -> list[dict]:
    """The retrieved chunks in the order search put them."""
    rows = trace["retrieval"]
    return sorted(rows, key=lambda row: row["scores"].get("retrieval_rank", row["rank"]))


def after_reranking(trace: dict) -> list[dict]:
    """The retrieved chunks in their final order."""
    return sorted(trace["retrieval"], key=lambda row: row["rank"])


def movement(row: dict) -> int:
    """Places gained by reranking; negative if the chunk fell."""
    return int(row["scores"].get("retrieval_rank", row["rank"])) - row["rank"]


def rejected_by_reranking(row: dict) -> bool:
    return row["excluded_reason"] in RERANK_REJECTIONS


def sources(trace: dict) -> list[dict]:
    """What the model was given, in the order of the [n] numbers."""
    used = [row for row in trace["retrieval"] if row["source_number"] is not None]
    return sorted(used, key=lambda row: row["source_number"])


def left_out(trace: dict) -> list[dict]:
    """Retrieved chunks the model never saw."""
    return [row for row in after_reranking(trace) if row["source_number"] is None]


def cited_numbers(trace: dict) -> set[int]:
    return {citation["number"] for citation in trace["citations"]}


def stage_cards(trace: dict) -> list[dict]:
    """The five boxes of "How this answer was made": name, outcome and time."""
    retrieval = details_of(trace, "retrieval")
    reranking = details_of(trace, "reranking")
    context = details_of(trace, "context")
    queries = len(retrieval.get("queries", [])) or 1

    def duration(*names: str) -> int:
        return sum(s["duration_ms"] for s in trace["stages"] if s["name"] in names)

    changed = bool(stages_named(trace, "query_transformation"))
    return [
        {
            "key": "query",
            "name": "1. Query changes",
            "outcome": _count(queries, "search query", "search queries") if changed else "None",
            "ms": duration("query_transformation"),
        },
        {
            "key": "search",
            "name": "2. Search",
            "outcome": _count(retrieval.get("retrieved", 0), "chunk retrieved", "chunks retrieved"),
            "ms": duration("retrieval"),
        },
        {
            "key": "rerank",
            "name": "3. Rerank",
            "outcome": f"{reranking.get('scored', 0)} reranked, best {reranking.get('kept', 0)}"
            if reranking
            else "Off",
            "ms": duration("reranking"),
        },
        {
            "key": "context",
            "name": "4. Context",
            "outcome": f"{_count(len(sources(trace)), 'chunk', 'chunks')}, "
            f"{context.get('tokens', 0)} tokens",
            "ms": duration("context"),
        },
        {
            "key": "answer",
            "name": "5. Answer",
            "outcome": _count(len(cited_numbers(trace)), "citation", "citations"),
            "ms": duration("generation", "citations"),
        },
    ]


def _count(number: int, one: str, many: str) -> str:
    return f"{number} {one if number == 1 else many}"


def seconds(milliseconds: int) -> str:
    """A short, readable duration."""
    return f"{milliseconds} ms" if milliseconds < 100 else f"{milliseconds / 1000:.1f} s"
