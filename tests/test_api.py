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
    assert client.post("/correct", json={"text": ""}).json() == {"original": "", "corrected": "", "changes": [],
                                                                  "suggestions": []}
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


def test_suggest_accepts_raw_text(client):
    # trailing space: the last word is finished, so suggest the next word from the whole text
    r = client.post("/suggest", json={"text": "mein kal ", "user_style": {}})
    assert r.status_code == 200 and r.json()["suggestions"]
    same = client.post("/suggest", json={"context": "mein kal", "prefix": "", "user_style": {}})
    assert r.json() == same.json()
    # no trailing space: the last word is a prefix being typed
    r = client.post("/suggest", json={"text": "mein kal aa", "top_k": 2, "user_style": {}})
    s = r.json()["suggestions"]
    assert r.status_code == 200 and s and all(x["word"].startswith("aa") for x in s)
    assert r.json() == client.post("/suggest", json={"context": "mein kal", "prefix": "aa", "top_k": 2}).json()


def test_suggest_rejects_unknown_or_conflicting_fields(client):
    # previously an unknown field was dropped silently and the endpoint answered {"suggestions": []}
    assert client.post("/suggest", json={"txt": "mein kal "}).status_code == 422
    assert client.post("/suggest", json={"text": "mein ", "context": "mein"}).status_code == 422
    assert client.post("/suggest", json={"text": ""}).json() == {"suggestions": []}


def test_demo_page_served(client):
    r = client.get("/demo")
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/html")
    assert "/correct" in r.text and "/suggest" in r.text and "<textarea" in r.text


def test_root_redirects_to_demo(client):
    r = client.get("/", follow_redirects=False)
    assert r.status_code == 307 and r.headers["location"] == "/demo"
