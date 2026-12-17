"""Evaluation screen: run pipelines against a set of questions and compare them."""

import altair as alt
import pandas as pd
import streamlit as st

import scoring
import ui
from api_client import Api, ApiError

MAX_PIPELINES = 4
# Checked to stay distinct for colour-blind readers; line dashes back the colours up.
COLOURS = ["#2b4acb", "#b4560a", "#00805f", "#c2338a"]
DASHES = [[1, 0], [7, 4], [2, 3], [9, 3, 2, 3]]
MAX_CHART_K = 20
STANDARD_PIPELINES = {
    "dense": {"retrieval": {"strategy": "dense", "parameters": {"top_k": 5}}},
    "hybrid": {"retrieval": {"strategy": "hybrid", "parameters": {"top_k": 5}}},
    "hybrid + rerank": {
        "retrieval": {"strategy": "hybrid", "parameters": {"top_k": 5}},
        "reranking": {"strategy": "cross_encoder", "parameters": {"candidate_k": 20}},
    },
}


def show(api: Api, collection_id: str, build_id: str | None) -> None:
    st.subheader("Compare pipelines")
    if build_id is None:
        st.info("Build an index on the Documents screen first.")
        return
    new_experiment(api, collection_id, build_id)
    experiments = {e["id"]: e for e in api.experiments() if e["collection_id"] == collection_id}
    if not experiments:
        st.info("No experiments yet. Choose questions and pipelines above, then run one.")
        return
    if st.session_state.get("keep_experiment") not in experiments:
        st.session_state["keep_experiment"] = next(iter(experiments))
    experiment_id = st.selectbox(
        "Experiment",
        list(experiments),
        format_func=lambda i: experiments[i]["name"],
        key="keep_experiment",
    )
    show_experiment(api, experiment_id)


# --- Starting an experiment --------------------------------------------------------


def import_questions(api: Api) -> None:
    """Create a dataset from a JSONL or CSV file."""
    name = st.text_input("Name of the question set")
    file = st.file_uploader("Questions file", type=["jsonl", "csv"])
    st.caption(
        "One question per line with question, reference_answer, relevant_documents, "
        "relevant_passages and answerable."
    )
    if st.button("Import", disabled=not (name.strip() and file)):
        dataset = api.create_dataset(name.strip())
        try:
            added = api.import_questions(dataset["id"], file.name, file.getvalue())["added"]
        except ApiError:
            api.delete_dataset(dataset["id"])  # leave no empty set behind
            raise
        st.session_state["keep_dataset"] = dataset["id"]
        st.session_state["flash"] = f"Imported {added} questions."
        st.rerun()


def add_standard_pipelines(api: Api) -> None:
    existing = {p["name"] for p in api.pipelines()}
    for name, config in STANDARD_PIPELINES.items():
        if name not in existing:
            api.create_pipeline(name, config)


def new_experiment(api: Api, collection_id: str, build_id: str) -> None:
    with st.expander("Run a new experiment", expanded=not api.experiments()):
        datasets = {d["id"]: d for d in api.datasets() if d["item_count"]}
        pipelines = {p["id"]: p for p in api.pipelines()}
        left, right = st.columns(2, gap="large")
        with left:
            if datasets:
                if st.session_state.get("keep_dataset") not in datasets:
                    st.session_state["keep_dataset"] = next(iter(datasets))
                dataset_id = st.selectbox(
                    "Questions",
                    list(datasets),
                    format_func=lambda i: (
                        f"{datasets[i]['name']} v{datasets[i]['version']} "
                        f"({datasets[i]['item_count']} questions)"
                    ),
                    key="keep_dataset",
                )
            else:
                dataset_id = None
                st.write("Import a set of questions first.")
            import_questions(api)
        with right:
            chosen = st.multiselect(
                f"Pipelines to compare (up to {MAX_PIPELINES}; the first is the baseline)",
                list(pipelines),
                format_func=lambda i: f"{pipelines[i]['name']} v{pipelines[i]['version']}",
                max_selections=MAX_PIPELINES,
            )
            st.button(
                "Add dense, hybrid and hybrid + rerank",
                on_click=add_standard_pipelines,
                args=(api,),
            )
            judge = st.checkbox("Grade answers with the language model (much slower)")
            name = st.text_input("Experiment name", placeholder="retrieval methods")
        if st.button("Run experiment", type="primary", disabled=not (dataset_id and chosen)):
            body = {
                "name": name.strip() or "experiment",
                "collection_id": collection_id,
                "dataset_id": dataset_id,
                "variants": [
                    {
                        "label": f"{pipelines[i]['name']} v{pipelines[i]['version']}",
                        "pipeline_id": i,
                        "index_build_id": build_id,
                    }
                    for i in chosen
                ],
                "evaluation": {"judge": {"enabled": judge}},
            }
            experiment = api.create_experiment(body)
            api.run_experiment(experiment["id"])
            st.session_state["keep_experiment"] = experiment["id"]
            st.rerun()


# --- Results -----------------------------------------------------------------------


def show_experiment(api: Api, experiment_id: str) -> None:
    experiment = api.experiment(experiment_id)
    evaluations = experiment["evaluations"]
    if not evaluations:
        st.write("This experiment has not been run.")
        if st.button("Run it"):
            api.run_experiment(experiment_id)
            st.rerun()
        return
    if any(e["status"] in ("queued", "running") for e in evaluations):
        watch(api, experiment_id)
        return
    for evaluation in evaluations:
        if evaluation["status"] == "failed":
            st.error(ui.plain(f"{evaluation['label']}: {evaluation['error_details']}"))
    finished = [e for e in evaluations if e["status"] == "succeeded"][:MAX_PIPELINES]
    if not finished:
        return
    results = {e["label"]: api.evaluation_results(e["id"]) for e in finished}

    failure_notice(results)
    retrieval_results(finished, results)
    answer_results(finished)
    question_results(results)
    if len(finished) == len(evaluations):
        st.download_button(
            "Download CSV",
            api.report_csv(experiment_id),
            file_name="experiment.csv",
            mime="text/csv",
        )


def failure_notice(results: dict) -> None:
    """Say how many questions failed, because they change what the scores mean."""
    lines = []
    for label, rows in results.items():
        failed = [row for row in rows if row["error"]]
        if failed:
            unscored = sum(not row["metrics_by_k"] for row in failed)
            lines.append(
                f"{label}: {len(failed)} of {len(rows)} questions got no answer "
                f"({unscored} of them have no retrieval scores). First error: "
                f"{failed[0]['error']}"
            )
    for line in lines:
        st.error(ui.plain(line))
    if lines:
        st.caption(
            "Scores only cover questions that could be scored. Do not compare pipelines "
            "until these errors are fixed and the experiment is run again."
        )


def watch(api: Api, experiment_id: str) -> None:
    """Show progress, and redraw the whole screen once everything has finished."""

    @st.fragment(run_every=3)
    def progress() -> None:
        evaluations = api.experiment(experiment_id)["evaluations"]
        for e in evaluations:
            total = e["snapshot"].get("questions") or 1
            st.progress(
                min(e["completed_questions"] / total, 1.0),
                text=ui.plain(f"{e['label']}: {e['completed_questions']} of {total} questions"),
            )
        if not any(e["status"] in ("queued", "running") for e in evaluations):
            st.rerun(scope="app")

    progress()


def number(value: float | None) -> str:
    return "–" if value is None else f"{value:.2f}"


def table(headers: list[str], rows: list[list[str]]) -> None:
    """A Markdown table with every column but the first aligned right."""
    lines = [
        "| " + " | ".join(headers) + " |",
        "|---|" + "---:|" * (len(headers) - 1),
        *("| " + " | ".join(row) + " |" for row in rows),
    ]
    st.markdown("\n".join(lines))


def retrieval_results(evaluations: list[dict], results: dict) -> None:
    """Precision, recall and the rest at a chosen k."""
    st.markdown("#### Retrieval")
    everything = [r for rows in results.values() for r in rows]
    levels = scoring.levels_present(everything)
    if not levels:
        st.info(
            "No retrieval scores: the questions name no relevant documents or passages, "
            "or the experiment was run before every k was saved. Run it again for the latter."
        )
        return
    left, right = st.columns(2)
    st.session_state.setdefault("keep_k", 5)
    k = left.number_input("k: how many top results to score", 1, 50, key="keep_k")
    level = right.selectbox("Judge relevance by", levels, format_func=scoring.LEVELS.get)
    st.caption("Changing k rescores the saved results. Nothing is run again.")

    shallow = [
        f"{e['label']} keeps {e['pipeline_config']['retrieval']['parameters']['top_k']}"
        for e in evaluations
        if e["pipeline_config"]["retrieval"]["parameters"]["top_k"] < k
    ]
    if shallow:
        st.warning(
            ui.plain(
                f"k is {k}, but {'; '.join(shallow)} chunks. The empty places count as misses, "
                "so precision cannot reach 1. Keep more chunks in the pipeline to score deeper."
            )
        )

    means = {
        label: {m: scoring.mean_at(rows, level, m, k) for m in scoring.RETRIEVAL_METRICS}
        for label, rows in results.items()
    }
    best = {
        m: max((v[m] for v in means.values() if v[m] is not None), default=None)
        for m in scoring.RETRIEVAL_METRICS
    }
    table(
        ["Pipeline", *(f"{title}@{k}" for title in scoring.RETRIEVAL_METRICS.values())],
        [
            [ui.plain(label)]
            + [
                f"**{number(v[m])}**" if v[m] == best[m] and len(means) > 1 else number(v[m])
                for m in scoring.RETRIEVAL_METRICS
            ]
            for label, v in means.items()
        ],
    )
    if len(means) > 1 and len({tuple(values.values()) for values in means.values()}) == 1:
        st.info(
            "Every pipeline has the same scores at this k, so their lines lie on top of each "
            "other. Try a smaller k, or more and harder questions."
        )
    left, right = st.columns(2)
    left.altair_chart(curve(results, level, "precision", k), use_container_width=True)
    right.altair_chart(curve(results, level, "recall", k), use_container_width=True)


def curve(results: dict, level: str, metric: str, k: int) -> alt.Chart:
    """One metric at every k for each pipeline, with the chosen k marked."""
    deepest = max(MAX_CHART_K, k)
    data = pd.DataFrame(
        [
            {"Pipeline": label, "k": i, "value": scoring.mean_at(rows, level, metric, i)}
            for label, rows in results.items()
            for i in range(1, deepest + 1)
        ]
    )
    labels = list(results)
    base = alt.Chart(data).encode(
        x=alt.X("k:Q", title="k", scale=alt.Scale(domain=[1, deepest])),
        y=alt.Y("value:Q", title=None, scale=alt.Scale(domain=[0, 1])),
        color=alt.Color(
            "Pipeline:N",
            scale=alt.Scale(domain=labels, range=COLOURS[: len(labels)]),
            legend=alt.Legend(orient="bottom", title=None),
        ),
        tooltip=["Pipeline:N", "k:Q", alt.Tooltip("value:Q", format=".2f")],
    )
    lines = base.mark_line(strokeWidth=2).encode(
        strokeDash=alt.StrokeDash(
            "Pipeline:N",
            scale=alt.Scale(domain=labels, range=DASHES[: len(labels)]),
            legend=None,
        )
    )
    points = base.mark_point(size=80, filled=True).transform_filter(alt.datum.k == k)
    marker = (
        alt.Chart(pd.DataFrame({"k": [k]}))
        .mark_rule(strokeDash=[3, 3])
        .encode(x=alt.X("k:Q", scale=alt.Scale(domain=[1, deepest])))
    )
    title = f"{scoring.RETRIEVAL_METRICS[metric]} for each k"
    return alt.layer(marker, lines, points).properties(title=title, height=240)


def answer_results(evaluations: list[dict]) -> None:
    """Quality of the answers and what they cost. None of this depends on k."""
    st.markdown("#### Answers")
    columns = {
        "correctness": "Correct",
        "faithfulness": "Faithful",
        "citation_correctness": "Citations right",
        "abstention_correct": "Answered or declined rightly",
    }
    present = [m for m in columns if any(m in e["summary"]["metrics"] for e in evaluations)]
    rows = []
    for e in evaluations:
        summary = e["summary"]
        latency = summary["latency_ms"].get("mean")
        rows.append(
            [ui.plain(e["label"])]
            + [number(summary["metrics"].get(m, {}).get("mean")) for m in present]
            + [
                "–" if latency is None else f"{latency / 1000:.1f}",
                f"{summary['input_tokens']:,}",
                str(summary["errors"]),
            ]
        )
    headers = [columns[m] for m in present]
    table(["Pipeline", *headers, "Seconds per answer", "Tokens in", "Errors"], rows)


def open_run(run_id: str) -> None:
    """Show a question's run in the Playground, stage by stage."""
    st.session_state["run_id"] = run_id
    st.session_state["keep_screen"] = "Playground"


def question_results(results: dict) -> None:
    st.markdown("#### Question by question")
    k = st.session_state.get("keep_k", 5)
    st.caption(f"P is precision@{k}, R is recall@{k}. Click one to see how that answer was made.")
    questions = next(iter(results.values()))
    by_item = {label: {r["item_id"]: r for r in rows} for label, rows in results.items()}
    widths = [4] + [2] * len(results)
    for column, title in zip(st.columns(widths), ["Question", *results], strict=True):
        column.caption(ui.plain(title))
    levels = scoring.levels_present([r for rows in results.values() for r in rows])
    page_size = 20
    pages = max(1, -(-len(questions) // page_size))
    page = st.number_input(f"Page of {pages}", 1, pages, 1) if pages > 1 else 1
    for question in questions[(page - 1) * page_size : page * page_size]:
        columns = st.columns(widths, vertical_alignment="center")
        columns[0].write(ui.plain(question["question"]))
        for column, (label, rows) in zip(columns[1:], by_item.items(), strict=True):
            result = rows.get(question["item_id"])
            if result is None or not result["run_id"]:
                column.write("Error" if result else "–")
                continue
            text = "Open"
            for level in levels:
                precision = scoring.value_at(result, level, "precision", k)
                if precision is not None:
                    recall = scoring.value_at(result, level, "recall", k)
                    text = f"P {precision:.2f} · R {recall:.2f}"
                    if result["error"]:
                        text += " (no answer)"
                    break
            else:
                if not result["metrics"].get("abstention_correct", 1):
                    text = "Should have declined"
            column.button(
                text,
                key=f"open_{label}_{question['item_id']}",
                on_click=open_run,
                args=(result["run_id"],),
            )
