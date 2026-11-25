from fastapi.testclient import TestClient
import pytest


@pytest.fixture(scope="module")
def client(trained_artifact, monkeypatch_module):
    monkeypatch_module.setenv("ARTIFACT_DIR", str(trained_artifact))
    from api.main import app

    with TestClient(app) as c:
        yield c


@pytest.fixture(scope="module")
def monkeypatch_module():
    mp = pytest.MonkeyPatch()
    yield mp
    mp.undo()


@pytest.fixture(scope="module")
def known_item(client):
    return client.get("/popular", params={"k": 1}).json()["recommendations"][0]["itemid"]


def test_root(client):
    r = client.get("/")
    assert r.status_code == 200 and r.json()["status"] == "online"


def test_health(client):
    data = client.get("/health").json()
    assert data["status"] == "healthy" and data["model_loaded"] is True


def test_model_info(client):
    data = client.get("/model/info").json()
    assert "ranker_lgbm" in data["metrics_test"]
    assert len(data["features"]) > 10


def test_recommend(client, known_item):
    r = client.post("/recommend", json={"items": [known_item], "k": 5})
    assert r.status_code == 200
    data = r.json()
    assert data["strategy"] == "ranker_lgbm"
    items = [x["itemid"] for x in data["recommendations"]]
    assert len(items) == 5 and known_item not in items
    assert [x["rank"] for x in data["recommendations"]] == [1, 2, 3, 4, 5]


def test_recommend_empty_session_falls_back_to_popularity(client):
    data = client.post("/recommend", json={"items": [], "k": 3}).json()
    assert data["strategy"] == "popularite" and len(data["recommendations"]) == 3


@pytest.mark.parametrize(
    "payload", [{"items": [1], "k": 0}, {"items": [1], "k": 51}, {"items": "x"}]
)
def test_recommend_validation(client, payload):
    assert client.post("/recommend", json=payload).status_code == 422


def test_similar_and_popular(client, known_item):
    assert client.get(f"/similar/{known_item}", params={"k": 3}).status_code == 200
    pop = client.get("/popular", params={"k": 4}).json()
    assert len(pop["recommendations"]) == 4


def test_service_unavailable_without_artifact(tmp_path, monkeypatch):
    import api.main as m

    monkeypatch.setenv("ARTIFACT_DIR", str(tmp_path))
    previous = m.service
    try:
        assert m.load_service() is None
        with TestClient(m.app) as c:
            m.service = None
            assert c.post("/recommend", json={"items": [1]}).status_code == 503
            assert c.get("/health").json()["model_loaded"] is False
    finally:
        m.service = previous
