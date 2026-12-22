"""Tests for the serving layer (FastAPI app, tokenizer, drift monitor).

Needs only serve/requirements.txt plus pytest and httpx, so CI can run it
without PyTorch. The tokenizer parity test runs when PyTorch is installed.
"""
import json
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from serve.monitor import DriftMonitor, psi
from serve.textproc import Encoder, tokenize

META = json.loads(Path("serve/model/meta.json").read_text())


@pytest.fixture(scope="module")
def client():
    from serve.app import app
    return TestClient(app)


def test_health_and_ready(client):
    assert client.get("/health").json() == {"status": "ok"}
    r = client.get("/ready").json()
    assert r["status"] == "ready" and r["model"] == "scratch-cnn"


def test_predict_returns_a_distribution(client):
    r = client.post("/v1/predict", json={"text": "I failed my driving test again."}).json()
    assert r["label"] in META["labels"]
    assert abs(sum(r["probabilities"].values()) - 1) < 1e-3
    assert r["confidence"] == max(r["probabilities"].values())


def test_model_gets_obvious_cases_right(client):
    texts = ["I'm so happy for you, that's wonderful!", "I really miss my grandmother, I feel so sad."]
    labels = [x["label"] for x in client.post("/v1/predict/batch", json={"texts": texts}).json()["results"]]
    assert labels == ["joy", "sadness"]


def test_batch_matches_single(client):
    texts = ["You did WHAT with my car?!", "Could you pass me the salt?", "This soup is disgusting."]
    batch = client.post("/v1/predict/batch", json={"texts": texts}).json()["results"]
    for t, b in zip(texts, batch):
        s = client.post("/v1/predict", json={"text": t}).json()
        assert s["label"] == b["label"] and abs(s["confidence"] - b["confidence"]) < 1e-4


@pytest.mark.parametrize("body", [{"text": ""}, {"text": "x" * 2001}, {"texts": []}, {"texts": ["a"] * 257}, {}])
def test_rejects_bad_input(client, body):
    path = "/v1/predict/batch" if "texts" in body else "/v1/predict"
    assert client.post(path, json=body).status_code == 422


def test_metrics_and_monitor_endpoints(client):
    client.post("/v1/predict", json={"text": "hello there"})
    m = client.get("/metrics").text
    assert "emotion_requests_total" in m and "emotion_drift_psi" in m
    st = client.get("/v1/monitor").json()
    assert st["n"] >= 1 and set(st["signals"]) == {"labels", "confidence", "vocabulary"}


def test_unknown_words_are_counted():
    enc = Encoder(["<pad>", "<unk>", "i", "am", "happy"], max_len=6)
    ids, oov = enc.encode("I am happy zxqv")
    assert ids == [2, 3, 4, 1, 0, 0] and oov == 0.25
    assert enc.encode("")[1] == 0.0


def test_tokenizer_matches_training_tokenizer():
    vocab = pytest.importorskip("src.scratch.vocab")
    for t in ["I can't believe it :) !!", "WOW... 100% sure?!", "e-mail me at 5pm ;-)"]:
        assert tokenize(t) == vocab.tokenize(t)


def test_psi_zero_for_identical_and_grows_with_shift():
    p = np.array([0.8, 0.1, 0.1])
    assert psi(p, p) == pytest.approx(0)
    assert psi([0.6, 0.2, 0.2], p) < psi([0.3, 0.4, 0.3], p)


def test_monitor_waits_for_a_full_window_then_alerts():
    m = DriftMonitor([0.9, 0.1], ref_conf=0.9, n_labels=2, window=10, ref_oov=0.0)
    for _ in range(9):
        m.update(1, 0.9)
    assert not m.state()["alert"]          # window not full yet
    m.update(1, 0.9)
    st = m.state()
    assert st["signals"]["labels"] and not st["signals"]["confidence"] and st["alert"]


def test_monitor_flags_confidence_and_vocabulary():
    m = DriftMonitor([0.5, 0.5], ref_conf=0.9, n_labels=2, window=4, ref_oov=0.01)
    for i in range(4):
        m.update(i % 2, 0.6, oov=0.2)
    s = m.state()["signals"]
    assert s == {"labels": False, "confidence": True, "vocabulary": True}
