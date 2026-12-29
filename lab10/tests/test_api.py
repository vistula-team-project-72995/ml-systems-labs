import json
import numpy as np
from fastapi.testclient import TestClient

from lab10.app.config import FIXTURE_PATH
from lab10.app.main import app
from lab10.app.preprocessing import normalize_uint8


def _sample_payload():
    data = np.load(FIXTURE_PATH)
    return {"image": normalize_uint8(data["images_uint8"][0])[0, 0].tolist()}


def test_health_and_single_load(tmp_path, monkeypatch):
    monkeypatch.setenv("REQUEST_LOG_PATH", str(tmp_path / "requests.jsonl"))
    with TestClient(app) as client:
        r = client.get("/health")
        assert r.status_code == 200
        body = r.json()
        assert body["status"] == "ok"
        assert body["model_loaded"] is True
        assert body["input_shape"] == [1, 1, 28, 28]
        session_id = id(app.state.model.session)
        assert client.post("/predict", json=_sample_payload()).status_code == 200
        assert id(app.state.model.session) == session_id


def test_predict_schema_and_logging(tmp_path, monkeypatch):
    log_file = tmp_path / "requests.jsonl"
    monkeypatch.setenv("REQUEST_LOG_PATH", str(log_file))
    with TestClient(app) as client:
        r = client.post("/predict", json=_sample_payload())
        assert r.status_code == 200
        body = r.json()
        probs = body["probabilities"]
        assert len(probs) == 10
        assert abs(sum(probs) - 1.0) < 1e-4
        assert all(0.0 <= p <= 1.0 for p in probs)
        assert 0 <= body["predicted_class"] <= 9
        assert abs(body["confidence"] - max(probs)) < 1e-5
        assert body["latency_ms"] >= 0.0

    lines = log_file.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1
    entry = json.loads(lines[0])
    for key in ["time", "input_hash", "prediction", "confidence", "latency_ms"]:
        assert key in entry


def test_predict_bad_inputs_return_400(tmp_path, monkeypatch):
    monkeypatch.setenv("REQUEST_LOG_PATH", str(tmp_path / "requests.jsonl"))
    bad_payloads = [
        {"image": [[0.0] * 28 for _ in range(27)]},
        {"image": [[0.0] * 29 for _ in range(28)]},
        {"image": [[200.0] * 28 for _ in range(28)]},
        {"image": [[-2.0] * 28 for _ in range(28)]},
        {"image": [["x"] * 28 for _ in range(28)]},
        {"wrong_field": 123},
    ]
    with TestClient(app) as client:
        for payload in bad_payloads:
            r = client.post("/predict", json=payload)
            assert r.status_code == 400, f"Expected 400 for {list(payload.keys())}, got {r.status_code}"
        nan_body = '{"image": ' + json.dumps([[0.0] * 28 for _ in range(28)]).replace("0.0", "NaN", 1) + "}"
        assert client.post("/predict", content=nan_body, headers={"Content-Type": "application/json"}).status_code == 400
        assert client.post("/predict", content="{not-json", headers={"Content-Type": "application/json"}).status_code == 400
