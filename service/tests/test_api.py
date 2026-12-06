from fastapi.testclient import TestClient
from app.main import app, rec

client = TestClient(app)
POP = rec.mv.sort_values("n_ratings", ascending=False).movieId.astype(int).tolist()


def test_health():
    r = client.get("/health"); assert r.status_code == 200 and r.json()["movies"] == rec.N


def test_recommend_shape_and_no_picks_returned():
    picks = POP[:5]
    r = client.post("/recommend", json={"movie_ids": picks, "hour": 21, "k": 12})
    assert r.status_code == 200
    j = r.json(); ids = [x["movie_id"] for x in j["items"]]
    assert len(ids) == 12 and len(set(ids)) == 12 and not set(ids) & set(picks)
    assert all(0 <= x["love_badge"] <= 100 for x in j["items"])
    assert j["timing_ms"]["total"] > 0


def test_cache_hit():
    body = {"movie_ids": POP[5:8], "hour": 13, "k": 5}
    client.post("/recommend", json=body); r = client.post("/recommend", json=body)
    assert r.json()["cached"] is True


def test_faiss_close_to_exact():
    body = {"movie_ids": POP[10:15], "k": 12}
    a = {x["movie_id"] for x in client.post("/recommend", json={**body, "mode": "faiss"}).json()["items"]}
    b = {x["movie_id"] for x in client.post("/recommend", json={**body, "mode": "exact"}).json()["items"]}
    assert len(a & b) >= 8


def test_context_changes_results():
    body = {"movie_ids": POP[:5], "k": 12}
    a = client.post("/recommend", json={**body, "hour": 15}).json()["items"]
    b = client.post("/recommend", json={**body, "hour": 23, "festival": "Halloween"}).json()["items"]
    assert [x["movie_id"] for x in a] != [x["movie_id"] for x in b]


def test_bad_inputs():
    assert client.post("/recommend", json={"movie_ids": []}).status_code == 422
    assert client.post("/recommend", json={"movie_ids": [-1]}).status_code == 422
    assert client.post("/recommend", json={"movie_ids": POP[:2], "hour": 30}).status_code == 422
    assert client.post("/recommend", json={"movie_ids": POP[:2], "festival": "Holi?"}).status_code == 422
    assert client.get("/movies/999999999/similar").status_code == 404


def test_search_and_similar():
    t = rec.mv.title[0][:5]
    assert len(client.get("/movies/search", params={"q": t}).json()) >= 1
    assert len(client.get(f"/movies/{POP[0]}/similar", params={"k": 5}).json()) == 5
