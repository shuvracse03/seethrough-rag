"""Every call the interface makes to the backend.

The interface never touches the database: what it shows comes from here.
"""

import os

import httpx

DEFAULT_URL = "http://127.0.0.1:8000"
PAGE_SIZE = 200  # the most the API returns at once
TIMEOUT_SECONDS = 900  # answering on a CPU can take minutes


class ApiError(Exception):
    """The backend refused a request or could not be reached. The message is for the user."""


class Api:
    """A thin, typed-by-name wrapper around the REST API."""

    def __init__(self, base_url: str | None = None):
        """`base_url` defaults to the BACKEND_URL environment variable, then localhost."""
        base = (base_url or os.environ.get("BACKEND_URL") or DEFAULT_URL).rstrip("/")
        self.base_url = base
        self.http = httpx.Client(base_url=f"{base}/api/v1", timeout=TIMEOUT_SECONDS)

    def _send(self, method: str, path: str, **options) -> httpx.Response:
        """Send one request, turning every failure into an ApiError."""
        try:
            response = self.http.request(method, path, **options)
        except httpx.HTTPError as exc:
            raise ApiError(f"Cannot reach the backend at {self.base_url} ({exc}).") from exc
        if response.is_error:
            raise ApiError(_error_message(response))
        return response

    def _get(self, path: str, **params):
        """GET a JSON answer. Parameters that are None are left out."""
        wanted = {name: value for name, value in params.items() if value is not None}
        return self._send("GET", path, params=wanted).json()

    def _post(self, path: str, body: dict | None = None):
        """POST a JSON body and return the JSON answer."""
        return self._send("POST", path, json=body).json()

    def _all(self, path: str, **params) -> list[dict]:
        """Every item of a paged list."""
        items: list[dict] = []
        while True:
            page = self._get(path, limit=PAGE_SIZE, offset=len(items), **params)
            items += page["items"]
            if not page["items"] or len(items) >= page["total"]:
                return items

    # --- Collections and documents ---------------------------------------

    def collections(self) -> list[dict]:
        return self._all("/collections")

    def create_collection(self, name: str) -> dict:
        return self._post("/collections", {"name": name})

    def documents(self, collection_id: str) -> list[dict]:
        """The collection's documents, without the deleted ones."""
        found = self._all(f"/collections/{collection_id}/documents")
        return [document for document in found if document["status"] != "deleted"]

    def upload(self, collection_id: str, filename: str, content: bytes) -> dict:
        path = f"/collections/{collection_id}/documents"
        return self._send("POST", path, files={"file": (filename, content)}).json()

    def delete_document(self, document_id: str) -> None:
        self._send("DELETE", f"/documents/{document_id}")

    def reprocess_document(self, document_id: str) -> dict:
        return self._post(f"/documents/{document_id}/reprocess")

    # --- Index builds and chunks -----------------------------------------

    def index_builds(self, collection_id: str) -> list[dict]:
        """Newest first."""
        return self._all(f"/collections/{collection_id}/index-builds")

    def index_build(self, build_id: str) -> dict:
        """A build with the outcome and chunk count of each document."""
        return self._get(f"/index-builds/{build_id}")

    def create_index_build(self, collection_id: str, strategy: str, parameters: dict) -> dict:
        body = {"chunking": {"strategy": strategy, "parameters": parameters}}
        return self._post(f"/collections/{collection_id}/index-builds", body)

    def activate_index_build(self, build_id: str) -> dict:
        return self._post(f"/index-builds/{build_id}/activate")

    def chunks(self, document_id: str, build_id: str) -> list[dict]:
        return self._all(f"/documents/{document_id}/chunks", index_build_id=build_id)

    def chunk(self, chunk_id: str) -> dict:
        return self._get(f"/chunks/{chunk_id}")

    # --- Questions and their traces --------------------------------------

    def strategies(self) -> dict:
        """The catalogue: every strategy with its parameters and defaults."""
        return self._get("/strategies")

    def ask(self, body: dict) -> dict:
        return self._post("/query", body)

    def run(self, run_id: str) -> dict:
        """Question, answer, settings and cost."""
        return self._get(f"/runs/{run_id}")

    def trace(self, run_id: str) -> dict:
        """Each stage, and every retrieved chunk."""
        return self._get(f"/runs/{run_id}/trace")

    # --- Pipelines, datasets and experiments -----------------------------

    def pipelines(self) -> list[dict]:
        return self._all("/pipelines")

    def create_pipeline(self, name: str, config: dict) -> dict:
        return self._post("/pipelines", {"name": name, "config": config})

    def datasets(self) -> list[dict]:
        return self._all("/datasets")

    def create_dataset(self, name: str) -> dict:
        return self._post("/datasets", {"name": name})

    def delete_dataset(self, dataset_id: str) -> None:
        self._send("DELETE", f"/datasets/{dataset_id}")

    def import_questions(self, dataset_id: str, filename: str, content: bytes) -> dict:
        path = f"/datasets/{dataset_id}/import"
        return self._send("POST", path, files={"file": (filename, content)}).json()

    def experiments(self) -> list[dict]:
        """Newest first."""
        return self._all("/experiments")

    def experiment(self, experiment_id: str) -> dict:
        """The definition and the latest evaluation of each pipeline."""
        return self._get(f"/experiments/{experiment_id}")

    def create_experiment(self, body: dict) -> dict:
        return self._post("/experiments", body)

    def run_experiment(self, experiment_id: str) -> dict:
        return self._post(f"/experiments/{experiment_id}/run")

    def report_csv(self, experiment_id: str) -> bytes:
        path = f"/experiments/{experiment_id}/report"
        return self._send("GET", path, params={"format": "csv"}).content

    def evaluation_results(self, evaluation_id: str) -> list[dict]:
        return self._get(f"/evaluations/{evaluation_id}/results")


def _error_message(response: httpx.Response) -> str:
    """The backend's explanation, with the details that help to fix the request."""
    try:
        body = response.json()
    except ValueError:
        return f"The backend answered with status {response.status_code}."
    detail = body.get("detail", body)
    if isinstance(detail, list):  # request validation: one entry per bad field
        return "; ".join(f"{item['loc'][-1]}: {item['msg']}" for item in detail)
    for error in body.get("errors", []):
        detail += f" {error.get('parameter', '')}: {error.get('message', error)}."
    return str(detail)
