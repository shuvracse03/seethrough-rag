"""Documents screen: upload, delete, build an index and look at a document's chunks."""

import streamlit as st

import ui
from api_client import Api, ApiError

FILE_TYPES = ["pdf", "docx", "pptx", "xlsx", "csv", "txt", "md", "html", "htm"]
# Statuses that change by themselves, so the screen watches them. "uploaded" is not
# one: such a document just waits for an index build.
WORKING = ("queued", "running", "parsing", "chunking", "embedding")


def show(api: Api, collection_id: str, build_id: str | None) -> None:
    documents = api.documents(collection_id)
    builds = api.index_builds(collection_id)
    in_build = {}
    if build_id:
        in_build = {d["document_id"]: d for d in api.index_build(build_id)["documents"]}

    upload_box(api, collection_id)
    build_notice(builds, documents, build_id, in_build)
    watch_progress(api, collection_id)
    confirm_delete(api, documents)

    left, right = st.columns(2, gap="large")
    with left:
        document_table(documents, in_build)
        build_form(api, collection_id, documents)
    with right:
        selected = st.session_state.get("document_id")
        document = next((d for d in documents if d["id"] == selected), None)
        document_detail(api, document, build_id, in_build)


# --- Uploading -----------------------------------------------------------------


def upload_box(api: Api, collection_id: str) -> None:
    """Choose files and send them. A new key each time empties the chooser."""
    key = f"files_{st.session_state.get('upload_round', 0)}"
    files = st.file_uploader("Add documents", type=FILE_TYPES, accept_multiple_files=True, key=key)
    if files and st.button(f"Upload {len(files)} file(s)", type="primary"):
        failed = []
        for file in files:
            try:
                result = api.upload(collection_id, file.name, file.getvalue())
                st.session_state["document_id"] = result["document_id"]
            except ApiError as error:
                failed.append(f"{file.name}: {error}")
        st.session_state["upload_round"] = st.session_state.get("upload_round", 0) + 1
        if failed:
            st.session_state["flash_error"] = " ".join(failed)
        else:
            st.session_state["flash"] = f"Uploaded {len(files)} file(s)."
        st.rerun()


def build_notice(builds, documents, build_id, in_build) -> None:
    """Say what the index build in use is missing."""
    if builds and builds[0]["status"] == "failed":
        st.error(f"The newest index build failed: {ui.plain(builds[0]['error_details'] or '')}")
    missing = [d for d in documents if d["id"] not in in_build]
    if build_id and missing:
        st.warning(
            f"{len(missing)} document(s) are not in this index build. "
            "Build a new index to search them."
        )


def watch_progress(api: Api, collection_id: str) -> None:
    """While something is being processed, check every few seconds and redraw when it changes."""

    def snapshot() -> list[str]:
        statuses = [d["status"] for d in api.documents(collection_id)]
        return statuses + [b["status"] for b in api.index_builds(collection_id)]

    seen = snapshot()
    if not any(status in WORKING for status in seen):
        return

    @st.fragment(run_every=3)
    def poll() -> None:
        st.info("Working in the background. This screen updates by itself.")
        if snapshot() != seen:
            st.rerun(scope="app")

    poll()


# --- The table and deleting ------------------------------------------------------


def ask_to_delete(document_id: str) -> None:
    st.session_state["confirm_delete"] = document_id


def select(document_id: str) -> None:
    st.session_state["document_id"] = document_id


def confirm_delete(api: Api, documents: list[dict]) -> None:
    """Deleting cannot be undone, so it is confirmed first."""
    wanted = st.session_state.get("confirm_delete")
    document = next((d for d in documents if d["id"] == wanted), None)
    if document is None:
        return
    with st.container(border=True):
        st.markdown(f"**Delete {ui.plain(document['filename'])}?**")
        st.write(
            "The file and its chunks are removed from every index build. "
            "Saved runs lose its text. This cannot be undone."
        )
        yes, no, _ = st.columns([2, 1, 5])
        if yes.button("Delete document", type="primary"):
            api.delete_document(wanted)
            del st.session_state["confirm_delete"]
            st.session_state["flash"] = f"Deleted {document['filename']}."
            st.rerun()
        if no.button("Keep it"):
            del st.session_state["confirm_delete"]
            st.rerun()


def document_table(documents: list[dict], in_build: dict) -> None:
    """One row per document: select it by its name, or delete it."""
    st.subheader(f"Documents ({len(documents)})")
    if not documents:
        st.info("No documents yet. Add some above.")
        return
    widths = [5, 3, 2, 2]
    for column, title in zip(st.columns(widths), ["Name", "Status", "Chunks", ""], strict=True):
        column.caption(title)
    for document in documents:
        name, status, chunks, delete = st.columns(widths, vertical_alignment="center")
        chosen = document["id"] == st.session_state.get("document_id")
        name.button(
            ui.plain(document["filename"]),
            key=f"select_{document['id']}",
            type="primary" if chosen else "secondary",
            on_click=select,
            args=(document["id"],),
            use_container_width=True,
        )
        status.write(document["status"].capitalize())
        entry = in_build.get(document["id"])
        chunks.write(str(entry["chunk_count"]) if entry else "–")
        delete.button(
            "Delete", key=f"delete_{document['id']}", on_click=ask_to_delete, args=(document["id"],)
        )


# --- One document -----------------------------------------------------------------


def document_detail(api: Api, document, build_id, in_build) -> None:
    """The chosen document and its chunks in the index build in use."""
    if document is None:
        st.info("Select a document to see its chunks.")
        return
    st.subheader(ui.plain(document["filename"]))
    st.caption(f"{file_size(document['file_size'])}, {document['status']}")
    again, delete, _ = st.columns([2, 1, 3])
    if again.button("Process again"):
        api.reprocess_document(document["id"])
        st.session_state["flash"] = "Queued. Build a new index to use the new text."
        st.rerun()
    delete.button("Delete", key="delete_selected", on_click=ask_to_delete, args=(document["id"],))

    if document["error_details"]:
        st.error(ui.plain(document["error_details"]))
    entry = in_build.get(document["id"])
    if build_id is None or entry is None:
        st.info("No chunks yet. Build an index to create them.")
        return
    for warning in entry["warnings"]:
        st.warning(ui.plain(warning))

    chunks = api.chunks(document["id"], build_id)
    wanted = st.text_input("Find in chunks", key="chunk_filter", placeholder="Type a word")
    shown = [c for c in chunks if wanted.casefold() in c["content"].casefold()]
    tokens = sum(c["token_count"] for c in chunks)
    noun = "chunk" if len(chunks) == 1 else "chunks"
    st.caption(f"{len(chunks)} {noun}, {tokens:,} tokens. Open a chunk to read it.")
    if wanted and not shown:
        st.write("No chunk contains that text.")

    page_size = 25
    pages = max(1, -(-len(shown) // page_size))
    page = st.number_input(f"Page of {pages}", 1, pages, 1) if pages > 1 else 1
    for chunk in shown[(page - 1) * page_size : page * page_size]:
        role = chunk["metadata"].get("role")
        ui.chunk_row(
            chunk["chunk_index"] + 1,
            document["filename"],
            chunk["content"],
            pages=chunk["metadata"].get("pages"),
            tokens=chunk["token_count"],
            tags=[role] if role and role != "chunk" else None,
        )


def file_size(size: int) -> str:
    """For example "310 bytes", "54 KB" or "1.2 MB"."""
    if size < 1024:
        return f"{size} bytes"
    if size < 1024 * 1024:
        return f"{size / 1024:,.0f} KB"
    return f"{size / 1024 / 1024:,.1f} MB"


# --- Building an index ------------------------------------------------------------


def build_form(api: Api, collection_id: str, documents: list[dict]) -> None:
    """Choose how to cut documents into chunks. The fields come from the strategy catalogue."""
    with st.expander("Build a new index", expanded=not api.index_builds(collection_id)):
        catalogue = {item["name"]: item for item in api.strategies()["chunking"]}
        default = next((n for n, item in catalogue.items() if item.get("default")), None)
        names = list(catalogue)
        name = st.selectbox(
            "Chunking", names, index=names.index(default) if default else 0, key="keep_chunking"
        )
        strategy = catalogue[name]
        st.caption(ui.plain(strategy["description"]))
        parameters = parameter_fields(name, strategy)
        if st.button("Build index", type="primary", disabled=not documents):
            api.create_index_build(collection_id, name, parameters)
            st.session_state.pop("keep_build", None)
            st.session_state["flash"] = "Index build started."
            st.rerun()


def parameter_fields(strategy_name: str, strategy: dict) -> dict:
    """A number box for each numeric setting; only changed values are sent."""
    changed = {}
    for name, default in strategy["defaults"].items():
        if isinstance(default, bool) or not isinstance(default, int | float):
            continue
        label = name.replace("_", " ").capitalize()
        value = st.number_input(label, value=default, key=f"param_{strategy_name}_{name}")
        if value != default:
            changed[name] = value
    return changed
