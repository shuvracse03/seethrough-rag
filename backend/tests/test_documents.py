"""Upload, duplicate, safety, job and delete behaviour."""

import hashlib

from app.core.config import get_settings
from app.services import job_service

CONTENT = b"Employees receive 20 days of leave."


def upload(client, collection_id, name="leave.txt", content=CONTENT):
    return client.post(
        f"/api/v1/collections/{collection_id}/documents", files={"file": (name, content)}
    )


def stored_files():
    return [p for p in get_settings().storage_dir.rglob("*") if p.is_file()]


def test_upload_then_job_succeeds(client, collection_id, run_jobs):
    response = upload(client, collection_id)
    assert response.status_code == 202
    body = response.json()
    assert body["job"]["status"] == body["document"]["status"] == "queued"
    assert body["document"]["checksum"] == hashlib.sha256(CONTENT).hexdigest()
    assert body["document"]["file_size"] == len(CONTENT)
    assert body["document"]["mime_type"] == "text/plain"

    run_jobs()

    job = client.get(f"/api/v1/jobs/{body['job_id']}").json()
    assert (job["status"], job["attempts"]) == ("succeeded", 1)
    assert job["finished_at"]
    document = client.get(f"/api/v1/documents/{body['document_id']}").json()
    assert document["status"] == "uploaded"
    listing = client.get(f"/api/v1/collections/{collection_id}/documents").json()
    assert listing["total"] == 1


def test_duplicate_is_rejected_until_deleted(client, collection_id):
    first = upload(client, collection_id).json()
    duplicate = upload(client, collection_id, name="copy.txt")
    assert duplicate.status_code == 409
    assert duplicate.json()["document_id"] == first["document_id"]
    assert len(stored_files()) == 1

    assert client.delete(f"/api/v1/documents/{first['document_id']}").status_code == 204
    assert client.get(f"/api/v1/documents/{first['document_id']}").status_code == 404
    assert stored_files() == []
    assert upload(client, collection_id).status_code == 202


def test_rejects_unsafe_files(client, collection_id, monkeypatch):
    assert upload(client, collection_id, name="run.exe").status_code == 415
    assert upload(client, collection_id, name="fake.pdf").status_code == 415
    assert upload(client, collection_id, content=b"").status_code == 415
    monkeypatch.setattr(get_settings(), "max_upload_mb", 0)
    assert upload(client, collection_id).status_code == 413
    assert stored_files() == []


def test_path_traversal_name_is_stripped(client, collection_id):
    body = upload(client, collection_id, name="../../etc/passwd.txt").json()
    assert body["document"]["filename"] == "passwd.txt"
    assert [p.name for p in stored_files()] == [body["document_id"]]


def test_missing_file_fails_then_retry_succeeds(client, collection_id, run_jobs):
    body = upload(client, collection_id).json()
    [path] = stored_files()
    path.unlink()
    run_jobs()
    job_url = f"/api/v1/jobs/{body['job_id']}"
    assert client.get(job_url).json()["status"] == "failed"
    assert client.get(f"/api/v1/documents/{body['document_id']}").json()["status"] == "failed"

    path.write_bytes(CONTENT)
    assert client.post(f"{job_url}/retry").status_code == 202
    run_jobs()
    job = client.get(job_url).json()
    assert (job["status"], job["attempts"]) == ("succeeded", 2)
    assert client.post(f"{job_url}/retry").status_code == 409


def test_queue_outage_is_recorded(client, collection_id, monkeypatch):
    def broken(_):
        raise ConnectionError("redis down")

    monkeypatch.setattr(job_service, "enqueue_ingestion", broken)
    response = upload(client, collection_id)
    assert response.status_code == 202
    assert response.json()["job"]["status"] == "failed"
    assert response.json()["document"]["status"] == "failed"


def test_reprocess_refuses_a_second_active_job(client, collection_id, run_jobs):
    url = f"/api/v1/documents/{upload(client, collection_id).json()['document_id']}/reprocess"
    assert client.post(url).status_code == 409
    run_jobs()
    assert client.post(url).status_code == 202


def test_deleting_collection_removes_everything(client, collection_id, run_jobs):
    body = upload(client, collection_id).json()
    assert client.delete(f"/api/v1/collections/{collection_id}").status_code == 204
    run_jobs()  # the queued job is now orphaned and must be ignored
    assert client.get(f"/api/v1/jobs/{body['job_id']}").status_code == 404
    assert stored_files() == []
