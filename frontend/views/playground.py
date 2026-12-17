"""Playground screen: ask a question and see how the answer was made, stage by stage."""

import html
import re

import streamlit as st

import query_settings
import run_trace
import ui
from api_client import Api, ApiError

CITATION = re.compile(r"\[(\d+)\]")


def show(api: Api, collection_id: str, build_id: str | None) -> None:
    for name, value in query_settings.DEFAULTS.items():
        st.session_state.setdefault(f"keep_{name}", value)

    if build_id is None:
        st.info("Build an index on the Documents screen first: there is nothing to search yet.")
        return
    settings_panel(api)
    count_controls()
    question_box(api, collection_id, build_id)

    run_id = st.session_state.get("run_id")
    if not run_id:
        return
    try:
        run, trace = api.run(run_id), api.trace(run_id)
    except ApiError as error:  # for example, its collection was deleted
        del st.session_state["run_id"]
        ui.show_error(error)
        return
    if run["collection_id"] != collection_id:
        return  # the last answer belongs to another collection
    answer_and_source(run, trace)
    st.subheader("How this answer was made")
    stage_boxes(trace)
    view = STAGE_VIEWS[st.session_state.get("stage", "rerank")]
    view(api, collection_id, run, trace)


# --- Settings and the question ---------------------------------------------------


def values() -> dict:
    """The current value of every setting control."""
    return {name: st.session_state[f"keep_{name}"] for name in query_settings.DEFAULTS}


def load_pipeline(pipelines: dict) -> None:
    """Copy a saved pipeline's settings into the controls."""
    pipeline = pipelines.get(st.session_state["pipeline_choice"])
    if pipeline:
        for name, value in query_settings.from_api(pipeline["config"]).items():
            st.session_state[f"keep_{name}"] = value


def save_pipeline(api: Api) -> None:
    name = st.session_state.get("pipeline_name", "").strip()
    if not name:
        st.session_state["flash_error"] = "Give the pipeline a name first."
        return
    try:
        api.create_pipeline(name, query_settings.to_api(values()))
        st.session_state["flash"] = f"Saved pipeline {name}."
    except ApiError as error:
        st.session_state["flash_error"] = str(error)


def settings_panel(api: Api) -> None:
    catalogue = api.strategies()
    searches = [item["name"] for item in catalogue["retrieval"]]
    rerankers = [
        m for item in catalogue.get("reranking", []) for m in item.get("allowed_models", [])
    ]
    with st.expander("Settings: query changes, search, context and model"):
        before, search, after = st.columns(3, gap="large")
        with before:
            st.markdown("**Before search**")
            st.checkbox("Rewrite the question", key="keep_rewrite")
            st.checkbox("Multi-query", key="keep_multi_query")
            if st.session_state["keep_multi_query"]:
                st.number_input("Extra phrasings", 1, 5, key="keep_variants")
            st.checkbox("HyDE (search with a made-up answer)", key="keep_hyde")
            pipelines = {p["id"]: p for p in api.pipelines()}
            st.selectbox(
                "Load a saved pipeline",
                [None, *pipelines],
                format_func=lambda i: "–" if i is None else pipeline_label(pipelines[i]),
                key="pipeline_choice",
                on_change=load_pipeline,
                args=(pipelines,),
            )
        with search:
            st.markdown("**Search**")
            st.selectbox("Method", searches, key="keep_search")
            st.selectbox(
                "Reranker model",
                [None, *rerankers],
                format_func=lambda m: "Default" if m is None else m,
                key="keep_reranker_model",
            )
            if st.session_state["keep_search"] == "hybrid":
                st.number_input("Dense candidates", 1, 100, key="keep_dense_candidates")
                st.number_input("BM25 candidates", 1, 100, key="keep_bm25_candidates")
        with after:
            st.markdown("**Context and answer**")
            st.checkbox("Show the parent chunk", key="keep_expand_parent")
            st.number_input("Neighbouring chunks to add", 0, 3, key="keep_adjacent_chunks")
            st.checkbox("Compress to relevant sentences", key="keep_compress")
            st.number_input(
                "Context limit (tokens)", 100, 6000, step=100, key="keep_max_context_tokens"
            )
            st.text_input("Model", key="keep_model", placeholder="Default chat model")
            st.text_input("Pipeline name", key="pipeline_name")
            st.button("Save as pipeline", on_click=save_pipeline, args=(api,))


def pipeline_label(pipeline: dict) -> str:
    return f"{pipeline['name']} v{pipeline['version']}"


def keep_within_retrieved() -> None:
    """You cannot keep more than were retrieved: move the other number along."""
    st.session_state["keep_retrieve"] = max(
        st.session_state["keep_retrieve"], st.session_state["keep_keep"]
    )


def retrieved_above_keep() -> None:
    st.session_state["keep_keep"] = min(
        st.session_state["keep_keep"], st.session_state["keep_retrieve"]
    )


def count_controls() -> None:
    """How many chunks to fetch, and how many of them the model gets."""
    reranks = st.session_state["keep_rerank"]
    retrieve, rerank, keep = st.columns(3, vertical_alignment="bottom")
    retrieve.number_input(
        "Chunks to retrieve",
        1,
        query_settings.MAX_RETRIEVE,
        key="keep_retrieve",
        disabled=not reranks,
        on_change=retrieved_above_keep,
    )
    rerank.toggle("Rerank them", key="keep_rerank")
    keep.number_input(
        "Keep after reranking" if reranks else "Chunks to use",
        1,
        query_settings.MAX_KEEP,
        key="keep_keep",
        on_change=keep_within_retrieved,
    )


def question_box(api: Api, collection_id: str, build_id: str) -> None:
    with st.form("ask", border=False):
        question = st.text_input("Your question", key="keep_question")
        asked = st.form_submit_button("Ask", type="primary")
    if not asked or not question.strip():
        return
    body = {
        "collection_id": collection_id,
        "index_build_id": build_id,
        "query": question,
        **query_settings.to_api(values()),
    }
    with st.spinner("Searching and writing the answer. On a CPU this can take a while."):
        try:
            st.session_state["run_id"] = api.ask(body)["run_id"]
        except ApiError as error:
            ui.show_error(error)
            return
    st.session_state["source"] = 1


# --- The answer and its source -----------------------------------------------------


def choose_source(number: int) -> None:
    st.session_state["source"] = number


def open_document(document_id: str) -> None:
    st.session_state["keep_screen"] = "Documents"
    st.session_state["document_id"] = document_id


def answer_and_source(run: dict, trace: dict) -> None:
    """The answer on the left, the chunk behind the chosen number on the right."""
    left, right = st.columns([5, 4], gap="large")
    with left.container(border=True):
        st.markdown("**Answer**")
        marked = CITATION.sub(r'<span class="cite">\1</span>', html.escape(trace["answer"] or ""))
        ui.block("", "reading answer", inner=marked)
        st.caption(f"{ui.plain(run['query'])} · {run_trace.seconds(trace['latency_ms'])}")
        for warning in run["warnings"]:
            st.warning(ui.plain(warning))

    used = {row["source_number"]: row for row in run_trace.sources(trace)}
    cited = sorted(run_trace.cited_numbers(trace))
    with right.container(border=True):
        if not cited:
            st.write("The answer cites no source.")
            return
        number = st.session_state.get("source")
        number = number if number in cited else cited[0]
        for column, n in zip(st.columns(max(len(cited), 4)), cited, strict=False):
            column.button(
                f"Source {n}",
                key=f"source_{n}",
                type="primary" if n == number else "secondary",
                on_click=choose_source,
                args=(n,),
            )
        row = used[number]
        where = ui.plain(row["document_name"] or "Deleted document")
        if row["pages"]:
            where += ", page " + ", ".join(str(p) for p in row["pages"])
        st.markdown(f"**{where}**")
        if row["context_text"] is None:
            st.caption("The document was deleted, so its text is gone.")
        else:
            # A citation points at the whole chunk, not at one sentence of it.
            ui.block(row["context_text"], "reading source")
        if row["document_id"]:
            st.button(
                "See all chunks of this document",
                on_click=open_document,
                args=(row["document_id"],),
            )


# --- The five stages ------------------------------------------------------------------


def choose_stage(key: str) -> None:
    st.session_state["stage"] = key


def stage_boxes(trace: dict) -> None:
    """One button per stage with its outcome and time."""
    cards = run_trace.stage_cards(trace)
    total = sum(card["ms"] for card in cards) or 1
    current = st.session_state.get("stage", "rerank")
    for column, card in zip(st.columns(len(cards)), cards, strict=True):
        column.button(
            f"**{card['name']}**  \n{card['outcome']}  \n{run_trace.seconds(card['ms'])}",
            key=f"stage_{card['key']}",
            type="primary" if card["key"] == current else "secondary",
            on_click=choose_stage,
            args=(card["key"],),
            use_container_width=True,
        )
        column.progress(min(card["ms"] / total, 1.0))


def retrieved_row(row: dict, position: int, tags: list[str]) -> None:
    """A row of the run's retrieval results."""
    ui.chunk_row(
        position,
        row["document_name"] or "Deleted document",
        row["content"],
        pages=row["pages"],
        tags=tags,
    )


def query_stage(api: Api, collection_id: str, run: dict, trace: dict) -> None:
    st.markdown("**What you typed**")
    ui.block(run["query"], "query")
    steps = {
        s["details"]["strategy"]: s for s in run_trace.stages_named(trace, "query_transformation")
    }
    for name, label in run_trace.TRANSFORMATIONS.items():
        stage = steps.get(name)
        if stage is None:
            st.markdown(f"**{label}**: off")
            continue
        details = stage["details"]
        st.markdown(f"**{label}**")
        st.caption(
            f"{ui.plain(details['model'])}, {run_trace.seconds(stage['duration_ms'])}, "
            f"{details.get('input_tokens', 0)} tokens in, {details.get('output_tokens', 0)} out. "
            "Searches after this step:"
        )
        for query in details.get("queries", []):
            st.caption(ui.plain(query["origin"].replace("_", " ")))
            ui.block(query["text"], "query")
    st.caption("Only the search uses these. Reranking and the answer use your own words.")


def search_stage(api: Api, collection_id: str, run: dict, trace: dict) -> None:
    queries = run_trace.search_queries(trace)
    details = run_trace.details_of(trace, "retrieval")
    st.write(f"Search method: {details.get('strategy', '')}.")
    if not queries:
        return
    index = st.selectbox(
        "Show results for",
        range(len(queries)),
        format_func=lambda i: f"{queries[i]['origin']}: {queries[i]['query'][:150]}",
        key="query_choice",
    )
    index = index if index is not None and index < len(queries) else 0
    query = queries[index]
    rows = {row["chunk_id"]: row for row in trace["retrieval"]}
    names = {d["id"]: d["filename"] for d in api.documents(collection_id)}

    left, right = st.columns(2, gap="large")
    with left:
        st.markdown("**Retrieved for this query**")
        ranks = {
            label: [hit["chunk_id"] for hit in query[key]]
            for label, key in (("dense", "dense_results"), ("BM25", "bm25_results"))
            if key in query
        }
        for position, hit in enumerate(query["results"], start=1):
            tags = [
                f"{label} #{ids.index(hit['chunk_id']) + 1}"
                if hit["chunk_id"] in ids
                else f"{label} not found"
                for label, ids in ranks.items()
            ] or [f"score {hit['score']:.3f}"]
            row = rows.get(hit["chunk_id"]) or lookup(api, hit["chunk_id"], names)
            retrieved_row(row, position, tags)
    with right:
        st.markdown(f"**Retrieved, {len(queries)} query(ies) combined**")
        for position, row in enumerate(run_trace.before_reranking(trace), start=1):
            score = row["scores"].get("retrieval_score", row["score"])
            retrieved_row(row, position, [f"score {score:.3f}"])


def lookup(api: Api, chunk_id: str, names: dict) -> dict:
    """A chunk one query found but the combined list left out."""
    try:
        chunk = api.chunk(chunk_id)
    except ApiError:
        return {"document_name": None, "content": None, "pages": []}
    return {
        "document_name": names.get(chunk["document_id"]),
        "content": chunk["content"],
        "pages": chunk["metadata"].get("pages", []),
    }


def rerank_stage(api: Api, collection_id: str, run: dict, trace: dict) -> None:
    if not run_trace.is_reranked(trace):
        st.write("Reranking was off: the search order was used as it is.")
        return
    details = run_trace.details_of(trace, "reranking")
    st.write(
        f"A cross-encoder read your question with all {details['scored']} retrieved chunks and "
        f"ordered them again. {details['kept']} were kept."
    )
    before, after = st.columns(2, gap="large")
    with before:
        st.markdown("**Before: order from search**")
        for position, row in enumerate(run_trace.before_reranking(trace), start=1):
            score = row["scores"].get("retrieval_score", 0)
            retrieved_row(row, position, [f"search score {score:.3f}"])
    with after:
        st.markdown("**After: reranked**")
        for row in run_trace.after_reranking(trace):
            move = run_trace.movement(row)
            if move > 0:
                tags = [f":green[▲ {move}, was #{row['rank'] + move}]"]
            elif move < 0:
                tags = [f":red[▼ {-move}, was #{row['rank'] + move}]"]
            else:
                tags = ["same place"]
            tags.append(f"rerank score {row['scores'].get('rerank_score', 0):.2f}")
            if run_trace.rejected_by_reranking(row):
                tags.append(":gray[dropped]")
            retrieved_row(row, row["rank"], tags)


def context_stage(api: Api, collection_id: str, run: dict, trace: dict) -> None:
    details = run_trace.details_of(trace, "context")
    limit = run["config"].get("context", {}).get("max_context_tokens", 2000)
    used = details.get("tokens", 0)
    st.write(f"Exactly what the model was given: {used:,} of {limit:,} tokens.")
    st.progress(min(used / limit, 1.0))
    cited = run_trace.cited_numbers(trace)
    for row in run_trace.sources(trace):
        number = row["source_number"]
        tags = [f"source {number}", ":green[cited]" if number in cited else "not cited"]
        ui.chunk_row(
            number,
            row["document_name"] or "Deleted document",
            row["context_text"],
            pages=row["pages"],
            tags=tags,
        )
    st.markdown("**Left out**")
    dropped = run_trace.left_out(trace)
    if not dropped:
        st.write("Nothing was left out.")
    for row in dropped:
        retrieved_row(row, row["rank"], [ui.plain(row["excluded_reason"] or "not used")])


def answer_stage(api: Api, collection_id: str, run: dict, trace: dict) -> None:
    generation = run["config"].get("generation", {})
    facts = {
        "Model": run["chat_model"],
        "Prompt version": run["prompt_version"],
        "Temperature": generation.get("temperature", 0),
        "Tokens, all model calls": f"{run['input_tokens'] or 0:,} in, "
        f"{run['output_tokens'] or 0:,} out",
        "Total time": run_trace.seconds(run["latency_ms"]),
        "Stopped because": run["finish_reason"] or "–",
        "Said it does not know": "yes" if run["abstained"] else "no",
    }
    left, right = st.columns(2, gap="large")
    left.markdown(
        "| | |\n|---|---|\n" + "\n".join(f"| {k} | {ui.plain(v)} |" for k, v in facts.items())
    )
    with right:
        st.markdown("**Citations**")
        if not trace["citations"]:
            st.write("None.")
        for citation in trace["citations"]:
            page = f", page {citation['page']}" if citation["page"] else ""
            st.markdown(f"{citation['number']}. {ui.plain(citation['document_name'])}{page}")


STAGE_VIEWS = {
    "query": query_stage,
    "search": search_stage,
    "rerank": rerank_stage,
    "context": context_stage,
    "answer": answer_stage,
}
