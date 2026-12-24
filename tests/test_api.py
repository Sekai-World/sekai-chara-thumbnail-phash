import time
from pathlib import Path

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient

from sekai_card_id import api
from sekai_card_id.preprocess import Layout
from sekai_card_id.serving import Snapshot


class StubMatcher:
    layout = Layout.load("default")

    def match(self, cards, **kwargs):
        return [[] for _ in cards]


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(api, "load_release", lambda: Snapshot(StubMatcher(), "test"))
    with TestClient(api.app) as client:
        yield client


def wait(client, url):
    for _ in range(250):
        response = client.get(url)
        assert response.headers["cache-control"] == "no-store"
        job = response.json()
        if job["status"] in ("done", "failed"):
            return job
        time.sleep(0.02)
    pytest.fail("worker timed out")


def test_scan_progress_and_invalid_image(client):
    assert client.get("/healthz").json()["gallery"] == "test"
    assert client.get("/scan/unknown").status_code == 404
    shot = Path(__file__).parent / "fixtures/screenshots/card_list_2000x923_a.webp"
    response = client.post("/scan", files=[("files", ("bad", b"invalid")), ("files", ("a", shot.read_bytes()))])
    assert response.status_code == 202
    job = wait(client, response.json()["url"])
    assert job["processed"] == job["total"] == 2
    assert job["result"]["screenshots"] == [
        {"index": 0, "detected": 0, "rejected": "invalid_image"},
        {"index": 1, "detected": 40, "rejected": None},
    ]


def test_upload_limits(client, monkeypatch):
    assert client.post("/scan", content=b"").status_code == 422
    monkeypatch.setattr(api, "MAX_FILES", 1)
    assert client.post("/scan", files=[("files", ("a", b"x"))] * 2).status_code == 413
    monkeypatch.setattr(api, "MAX_BODY", 5)
    assert client.post("/scan", content=b"123456").status_code == 413
    monkeypatch.setattr(api, "MAX_ACTIVE", 0)
    assert client.post("/scan", content=b"x").status_code == 429


def test_inference_failure_does_not_stop_worker(client, monkeypatch):
    def fail(*args):
        raise ValueError("private details")

    with monkeypatch.context() as patch:
        patch.setattr(api, "scan_one", fail)
        job = wait(client, client.post("/scan", files={"files": b"x"}).json()["url"])
        assert job["status"] == "failed" and job["error"] == "scan_failed"
    assert wait(client, client.post("/scan", files={"files": b"x"}).json()["url"])["status"] == "done"
