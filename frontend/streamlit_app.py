"""The interface: a top bar to pick what you work on, and four screens.

Run from the `frontend` folder: streamlit run streamlit_app.py
"""

import streamlit as st

import ui
from api_client import Api, ApiError
from views import documents, evaluation, glossary, playground

SCREENS = {
    "Documents": documents.show,
    "Playground": playground.show,
    "Evaluation": evaluation.show,
    "Glossary": glossary.show,
}


@st.cache_resource
def connect() -> Api:
    """One HTTP client, shared by every rerun."""
    return Api()


def keep_settings() -> None:
    """Streamlit forgets a control's value when its screen is not shown. Keep ours."""
    for key in list(st.session_state):
        if str(key).startswith("keep_"):
            st.session_state[key] = st.session_state[key]


def build_label(build: dict) -> str:
    """For example: "recursive 512, 17 Dec 10:12 (active)"."""
    size = build["chunking_config"].get("chunk_size") or build["chunking_config"].get(
        "max_chunk_size"
    )
    name = f"{build['chunking_strategy']} {size}" if size else build["chunking_strategy"]
    when = build["created_at"][5:16].replace("T", " ")
    state = "" if build["status"] == "succeeded" else f", {build['status']}"
    return f"{name}, {when}{state}" + (" (active)" if build["is_active"] else "")


def new_collection(api: Api) -> None:
    """Create a collection and switch to it."""
    name = st.session_state.get("new_collection_name", "").strip()
    if not name:
        return
    try:
        st.session_state["keep_collection"] = api.create_collection(name)["id"]
        st.session_state["new_collection_name"] = ""
    except ApiError as error:
        st.session_state["flash_error"] = str(error)


def pick_workspace(api: Api) -> tuple[str | None, str | None]:
    """The collection and index build that every screen works on."""
    collections = {item["id"]: item["name"] for item in api.collections()}
    left, middle, right = st.columns([3, 1, 3], vertical_alignment="bottom")
    with middle.popover("New collection", use_container_width=True):
        st.text_input("Name", key="new_collection_name")
        st.button("Create", type="primary", on_click=new_collection, args=(api,))
    if not collections:
        return None, None

    if st.session_state.get("keep_collection") not in collections:
        st.session_state["keep_collection"] = next(iter(collections))
    collection_id = left.selectbox(
        "Collection", list(collections), format_func=collections.get, key="keep_collection"
    )

    builds = {build["id"]: build for build in api.index_builds(collection_id)}
    usable = [i for i, build in builds.items() if build["status"] == "succeeded"]
    if not usable:
        right.selectbox("Index build", ["None yet"], disabled=True)
        return collection_id, None
    # The active build, otherwise the newest: the same choice the backend makes.
    default = next((i for i in usable if builds[i]["is_active"]), usable[0])
    if st.session_state.get("keep_build") not in usable:
        st.session_state["keep_build"] = default
    build_id = right.selectbox(
        "Index build", usable, format_func=lambda i: build_label(builds[i]), key="keep_build"
    )
    return collection_id, build_id


def main() -> None:
    st.set_page_config(page_title="Enterprise RAG", layout="wide")
    st.html(ui.STYLES)
    keep_settings()
    api = connect()

    screen = st.radio(
        "Screen", list(SCREENS), key="keep_screen", horizontal=True, label_visibility="collapsed"
    )
    if screen == "Glossary":  # plain reading: needs no collection and no backend
        st.divider()
        glossary.show()
        return
    try:
        collection_id, build_id = pick_workspace(api)
        st.divider()
        if error := st.session_state.pop("flash_error", None):
            st.error(ui.plain(error))
        if message := st.session_state.pop("flash", None):
            st.success(ui.plain(message))
        if collection_id is None:
            st.info("Create a collection to start: it holds a set of documents.")
            return
        SCREENS[screen](api, collection_id, build_id)
    except ApiError as error:
        ui.show_error(error)


main()
