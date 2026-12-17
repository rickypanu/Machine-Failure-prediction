import os
import tempfile

os.environ["DB_PATH"] = os.path.join(tempfile.mkdtemp(), "test.db")
from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)
good = dict(air_temp=300, process_temp=310, rpm=1500, torque=40, tool_wear=100, type="M")


def test_predict():
    res = client.post("/predict", json=good)
    assert res.status_code == 200
    assert 0 <= res.json()["probability"] <= 1


def test_rejects_bad_type():
    assert client.post("/predict", json={**good, "type": "X"}).status_code == 422


def test_drift_needs_data():
    assert client.get("/drift").json()["status"] == "not enough data"
