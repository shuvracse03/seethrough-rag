"""Translate between the Playground's controls and the API's query settings."""

# The controls and their starting values. Streamlit keys are these names with "keep_" in front.
DEFAULTS = {
    "rewrite": False,
    "multi_query": False,
    "hyde": False,
    "variants": 3,
    "search": "dense",
    "dense_candidates": 30,
    "bm25_candidates": 30,
    "rerank": True,
    "reranker_model": None,  # None: the backend's default
    "retrieve": 20,
    "keep": 5,
    "expand_parent": False,
    "adjacent_chunks": 0,
    "compress": False,
    "max_context_tokens": 2000,
    "model": "",
}
MAX_RETRIEVE, MAX_KEEP = 100, 50


def to_api(values: dict) -> dict:
    """The query settings the API expects.

    With reranking, `retrieve` chunks are fetched and the best `keep` survive.
    Without it, only `keep` chunks are fetched.
    """
    transformations = []
    for name in ("rewrite", "multi_query", "hyde"):  # the API requires this order
        if values[name]:
            parameters = {"variants": values["variants"]} if name == "multi_query" else {}
            transformations.append({"strategy": name, "parameters": parameters})

    parameters = {"top_k": values["keep"]}
    if values["search"] == "hybrid":
        parameters["dense_candidates"] = values["dense_candidates"]
        parameters["bm25_candidates"] = values["bm25_candidates"]
    if values["search"] == "mmr":  # it needs more candidates than it returns
        parameters["candidate_k"] = min(max(20, values["keep"] * 2), MAX_RETRIEVE)

    reranking = {"strategy": "none", "parameters": {}}
    if values["rerank"]:
        candidates = max(values["retrieve"], values["keep"])
        reranking = {"strategy": "cross_encoder", "parameters": {"candidate_k": candidates}}
        if values["reranker_model"]:
            reranking["parameters"]["model"] = values["reranker_model"]

    settings = {
        "query_transformations": transformations,
        "retrieval": {"strategy": values["search"], "parameters": parameters},
        "reranking": reranking,
        "context": {
            name: values[name]
            for name in ("expand_parent", "adjacent_chunks", "compress", "max_context_tokens")
        },
        "generation": {},
    }
    if values["model"].strip():
        settings["generation"]["model"] = values["model"].strip()
    return settings


def from_api(config: dict) -> dict:
    """The control values for a saved pipeline's settings."""
    values = dict(DEFAULTS)
    for choice in config.get("query_transformations", []):
        if choice.get("enabled", True):
            values[choice["strategy"]] = True
            values["variants"] = choice.get("parameters", {}).get("variants", values["variants"])

    retrieval = config.get("retrieval", {})
    parameters = retrieval.get("parameters", {})
    values["search"] = retrieval.get("strategy") or "dense"
    values["keep"] = parameters.get("top_k", values["keep"])
    for name in ("dense_candidates", "bm25_candidates"):
        values[name] = parameters.get(name, values[name])

    reranking = config.get("reranking", {})
    values["rerank"] = reranking.get("strategy") == "cross_encoder"
    values["retrieve"] = reranking.get("parameters", {}).get("candidate_k", values["retrieve"])
    values["reranker_model"] = reranking.get("parameters", {}).get("model")

    for name, value in config.get("context", {}).items():
        if name in values:
            values[name] = value
    values["model"] = config.get("generation", {}).get("model") or ""
    return values
