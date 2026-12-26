"""Tests for A/B assignment and statistics (serve/ab.py) and the service's experiment endpoints."""
import math

import numpy as np
import pytest
from fastapi.testclient import TestClient

from serve.ab import (Experiment, assign, bucket, decide, msprt_lambda, norm_ppf, norm_sf, ratio_stats,
                      sample_size, srm_p, z_test)


def test_assignment_is_sticky_and_follows_the_split():
    assert assign("user-1", "exp") == assign("user-1", "exp")
    share = np.mean([assign(f"u{i}", "exp", 0.3) == "B" for i in range(20000)])
    assert abs(share - 0.3) < 0.01
    # a different experiment reshuffles users
    same = np.mean([assign(f"u{i}", "e1") == assign(f"u{i}", "e2") for i in range(5000)])
    assert 0.45 < same < 0.55
    assert 0 <= bucket("x", "y") < 1


def test_decide():
    p = np.array([[0.55, 0.05, 0, 0, 0.4, 0, 0], [0.9, 0, 0, 0, 0.1, 0, 0]])
    assert decide(p, "A", 0.6).tolist() == [0, 0]
    assert decide(p, "B", 0.6).tolist() == [4, 0]


def test_normal_helpers():
    assert norm_ppf(0.975) == pytest.approx(1.959964, abs=1e-5)
    assert norm_sf(1.959964) == pytest.approx(0.025, abs=1e-6)


def test_ratio_stats_reduce_to_the_binomial_with_one_request_per_unit():
    rng = np.random.default_rng(0)
    y = (rng.random(1000) < 0.3).astype(float)
    n = np.ones_like(y)
    r, v = ratio_stats(y.sum(), n.sum(), (y * y).sum(), (y * n).sum(), (n * n).sum(), len(y))
    assert r == pytest.approx(y.mean())
    assert v == pytest.approx(y.var(ddof=1) / len(y))


def test_clustered_variance_is_larger_when_units_are_homogeneous():
    rng = np.random.default_rng(1)
    p_unit = rng.beta(2, 2, 500)           # every user has their own success rate
    n = rng.integers(5, 15, 500).astype(float)
    y = rng.binomial(n.astype(int), p_unit).astype(float)
    r, v = ratio_stats(y.sum(), n.sum(), (y * y).sum(), (y * n).sum(), (n * n).sum(), 500)
    assert v > 2 * r * (1 - r) / n.sum()


def test_z_test_and_srm():
    d, p = z_test(0.5, 0.0001, 0.53, 0.0001)
    assert d == pytest.approx(0.03) and p == pytest.approx(2 * norm_sf(0.03 / math.sqrt(0.0002)))
    assert srm_p(5000, 5000) == 1.0
    assert srm_p(5000, 5300) < 0.01
    assert srm_p(7000, 3000, split=0.3) == pytest.approx(1.0)


def test_msprt_grows_with_evidence():
    lam = msprt_lambda(np.array([0.0, 0.02, 0.04]), np.array([1e-4] * 3), tau=0.02)
    assert lam[0] < 1 < lam[1] < lam[2]
    assert msprt_lambda(0.02, 1e-6, 0.02) > msprt_lambda(0.02, 1e-4, 0.02)


def test_sample_size_matches_the_textbook_formula():
    # p = 0.5, detect 0.1: 2 * (1.96 + 0.8416)^2 * 0.25 / 0.01 = 392.4
    assert sample_size(0.5, 0.1) == 393
    assert sample_size(0.5, 0.1, design_effect=2.0, requests_per_unit=4) == math.ceil(392.4 * 2 / 4)


def test_experiment_endpoints(monkeypatch):
    import serve.app as app_module
    exp = Experiment("neutral-threshold", neutral_threshold=0.6)
    monkeypatch.setattr(app_module, "experiment", exp)
    client = TestClient(app_module.app)
    seen = {}
    for i in range(60):
        r = client.post("/v1/predict", json={"text": "I am so happy today!", "user_id": f"u{i}"}).json()
        seen[f"u{i}"] = r["variant"]
        again = client.post("/v1/predict", json={"text": "and still happy", "user_id": f"u{i}"}).json()
        assert again["variant"] == r["variant"]
        client.post("/v1/feedback", json={"user_id": f"u{i}", "correct": r["variant"] == "A" or i % 2 == 0})
    state = client.get("/v1/experiment").json()
    assert state["units"]["A"] + state["units"]["B"] == 60
    assert set(state["rate"]) == {"A", "B"} and 0 <= state["z_test_p"] <= 1
    assert state["srm_p"] > 0.001
    assert "variant" not in client.post("/v1/predict", json={"text": "no user"}).json()


def test_feedback_without_experiment_is_404():
    from serve.app import app
    import serve.app as app_module
    if app_module.experiment is None:
        assert TestClient(app).post("/v1/feedback", json={"user_id": "u", "correct": True}).status_code == 404
