from tests.conftest import VALID


def test_health(client):
    r = client.get("/health"); assert r.status_code == 200 and r.json()["model_loaded"] is True


def test_predict_ok(client):
    r = client.post("/predict", json=VALID); j = r.json()
    assert r.status_code == 200 and 0 <= j["churn_probability"] <= 1 and j["mode"] == "model"


def test_predict_rejects_malformed(client):
    assert client.post("/predict", json={**VALID, "tenure": "abc"}).status_code == 422
    assert client.post("/predict", json={}).status_code == 422


def test_unseen_category_warns(client):
    j = client.post("/predict", json={**VALID, "PaymentMethod": "Crypto"}).json()
    assert any("unseen" in w for w in j["warnings"])


def test_batch_endpoint(client):
    r = client.post("/predict_batch", json={"records": [VALID, {**VALID, "customerID": "T-2"}]})
    assert r.status_code == 200 and len(r.json()["predictions"]) == 2
    assert client.post("/predict_batch", json={"records": []}).status_code == 422
