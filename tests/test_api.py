import pytest
from fastapi.testclient import TestClient

from src.api import app as appmod


@pytest.fixture()
def client(engine):
    appmod.STATE["engine"], appmod.STATE["error"] = engine, None
    # lifespan would try to load real artifacts; replace the loader so tests control the engine
    appmod.load_engine = lambda: None
    with TestClient(appmod.app) as c:
        yield c


def test_suggest_schema_and_values(client):
    r = client.post("/suggest", json={"context": "mein kal", "prefix": "aa", "top_k": 2})
    assert r.status_code == 200
    s = r.json()["suggestions"]
    assert 1 <= len(s) <= 2 and all(set(x) == {"word", "score"} and x["word"].startswith("aa") for x in s)


def test_correct_schema(client):
    r = client.post("/correct", json={"text": "mein gharr ja raha hon", "user_style": {}})
    j = r.json()
    assert r.status_code == 200 and j["corrected"] == "mein ghar ja raha hon"
    assert j["changes"][0].keys() == {"original", "suggested", "confidence"}


def test_empty_and_invalid_inputs(client):
    assert client.post("/correct", json={"text": ""}).json() == {"original": "", "corrected": "", "changes": []}
    assert client.post("/suggest", json={"context": "", "prefix": ""}).json() == {"suggestions": []}
    assert client.post("/suggest", json={"context": "mein", "top_k": 0}).status_code == 422
    assert client.post("/correct", json={"text": 5}).status_code == 422
    assert client.post("/correct", json={}).status_code == 200


def test_unknown_words_and_style(client):
    r = client.post("/correct", json={"text": "Zxqwvbn kia", "user_style": {"kya": "kia"}})
    assert r.json()["corrected"] == "Zxqwvbn kia"


def test_missing_artifacts_handled_gracefully():
    appmod.STATE["engine"], appmod.STATE["error"] = None, "missing artifact: x"
    appmod.load_engine = lambda: None
    with TestClient(appmod.app) as c:
        assert c.get("/health").json()["ready"] is False
        assert c.post("/correct", json={"text": "hi"}).status_code == 503
        assert c.post("/suggest", json={"context": "hi"}).status_code == 503
