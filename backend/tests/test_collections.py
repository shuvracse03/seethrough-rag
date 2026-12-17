"""Collection endpoints."""

import uuid

URL = "/api/v1/collections"


def test_crud(client):
    created = client.post(URL, json={"name": " docs ", "metadata": {"team": "hr"}})
    assert created.status_code == 201
    body = created.json()
    assert (body["name"], body["metadata"]) == ("docs", {"team": "hr"})

    item = f"{URL}/{body['id']}"
    assert client.get(URL).json()["total"] == 1
    patched = client.patch(item, json={"description": "Handbook"}).json()
    assert (patched["name"], patched["description"]) == ("docs", "Handbook")
    assert client.delete(item).status_code == 204
    assert client.get(item).status_code == 404


def test_rejects_bad_input(client):
    assert client.post(URL, json={"name": "  "}).status_code == 422
    assert client.post(URL, json={"name": "a", "owner": "x"}).status_code == 422
    first = client.post(URL, json={"name": "a"}).json()
    assert client.post(URL, json={"name": "a"}).status_code == 409
    assert client.patch(f"{URL}/{first['id']}", json={"name": None}).status_code == 422
    assert client.get(f"{URL}/{uuid.uuid4()}").status_code == 404
