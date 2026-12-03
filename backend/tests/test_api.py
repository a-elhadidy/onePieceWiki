"""API tests. Skipped automatically if FastAPI isn't installed."""
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")  # TestClient needs httpx

from fastapi.testclient import TestClient  # noqa: E402


@pytest.fixture(scope="module")
def client(settings):
    from app import main

    main.settings = settings
    main.make_pipeline = lambda s: main.RAGPipeline(s, client=None)
    with TestClient(main.app) as c:
        yield c


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok" and r.json()["chunks"] > 0


def test_arcs(client):
    arcs = client.get("/arcs").json()
    assert arcs[0]["name"] == "Romance Dawn" and arcs[-1]["name"] == "Elbaf"


def test_chat(client):
    r = client.post("/chat", json={"question": "Who ate the Gomu Gomu no Mi?"})
    assert r.status_code == 200
    body = r.json()
    assert "Luffy" in body["answer"]
    assert body["sources"] and {"title", "page", "snippet"} <= body["sources"][0].keys()
    assert body["mode"] == "extractive"
    assert body["retrieval"]["candidates"] > 0 and body["retrieval"]["passages"] <= 5


def test_chat_validation(client):
    assert client.post("/chat", json={"question": ""}).status_code == 422


def test_search_respects_spoilers(client):
    r = client.post("/search", json={"query": "Gear 5", "progress_arc": "Arlong Park"})
    assert r.status_code == 200
    body = r.json()
    assert body["candidates"] and len(body["results"]) <= 5
    assert all(h["spoiler"] in ("None", "Romance Dawn", "Orange Town", "Syrup Village",
                                "Baratie", "Arlong Park") for h in body["candidates"])


def test_document(client):
    r = client.get("/document")
    assert r.status_code == 200 and r.headers["content-type"] == "application/pdf"
